import os
import copy
import time
import torch
from concurrent.futures import ThreadPoolExecutor

def install(cls):
    original = cls._decode
    original_clip = cls._decode_clip

    def clone_module(module, device):
        memo = {}
        for p in module.parameters():
            memo[id(p)] = torch.nn.Parameter(
                p.detach().to(device, copy=True),
                requires_grad=p.requires_grad,
            )
        for b in module.buffers():
            memo[id(b)] = b.detach().to(device, copy=True)
        return copy.deepcopy(module, memo).to(device).eval()

    def parallel_decode(self, z):
        home = z.device
        torch.cuda.synchronize(home)

        wall = time.perf_counter()
        pure = os.environ.get("R49_MODE") == "pure"
        limit = int(os.environ.get("R49_GPUS", "7"))
        baseline = None
        serial = None
        if not pure:
            t = time.perf_counter()
            baseline = original(self, z)
            torch.cuda.synchronize(home)
            serial = time.perf_counter() - t

        print("R48_SERIAL_SECONDS", serial, flush=True)
        print("R48_LATENT_SHAPE", tuple(z.shape), flush=True)

        size = self.tokens_chunk_size
        drop = self.config.token_drop
        pad = (-(z.shape[2] + drop)) % size
        count = (z.shape[2] + drop + pad) // size - int(drop > 0)

        zp = z
        if pad:
            zp = torch.cat(
                [z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)],
                dim=2,
            )

        clips = [
            zp[:, :, i * size : i * size + size + self.token_overlap]
            for i in range(count)
        ]

        print("R48_CLIP_COUNT", count, flush=True)
        print("R48_CLIP_SHAPES", [tuple(c.shape) for c in clips], flush=True)

        modules = (self.decoder, self.post_quant_conv)
        weight_bytes = sum(
            t.numel() * t.element_size()
            for m in modules
            for t in list(m.parameters()) + list(m.buffers())
        )

        print("R48_REPLICA_BYTES", weight_bytes, flush=True)

        peers = []
        for i in range(torch.cuda.device_count()):
            if i == home.index:
                continue
            free, total = torch.cuda.mem_get_info(i)
            print("R48_DEVICE_FREE", i, free, flush=True)
            if free > 2 * weight_bytes + 2 * 1024**3:
                peers.append(torch.device("cuda", i))

        devices = [home] + peers[: max(0, min(count, limit) - 1)]
        if len(devices) < 2:
            print("R48_INSUFFICIENT_PARALLELISM", flush=True)
            return original(self,z) if pure else baseline

        print("R48_DEVICES", devices, flush=True)
        t = time.perf_counter()

        replicas = [self]
        for d in devices[1:]:
            replica = copy.copy(self)
            replica._modules = dict(self._modules)
            replica.decoder = clone_module(self.decoder, d)
            replica.post_quant_conv = clone_module(self.post_quant_conv, d)
            replicas.append(replica)

        for d in devices:
            torch.cuda.synchronize(d)

        setup = time.perf_counter() - t
        print("R48_REPLICA_SETUP_SECONDS", setup, flush=True)

        results = [None] * count
        autocast = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        def worker(k):
            d = devices[k]
            with torch.cuda.device(d), torch.inference_mode():
                with torch.autocast("cuda", enabled=autocast, dtype=dtype):
                    for i in range(k, count, len(devices)):
                        inp = clips[i].to(d)
                        y = original_clip(replicas[k], inp)
                        results[i] = y.to(home)
                torch.cuda.synchronize(d)

        torch.cuda.synchronize(home)
        t = time.perf_counter()

        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            futures = [executor.submit(worker, k) for k in range(len(devices))]
            for f in futures:
                f.result()

        torch.cuda.synchronize(home)
        compute = time.perf_counter() - t

        cursor = 0

        def consume(inp):
            nonlocal cursor
            assert cursor < count
            assert inp.shape == clips[cursor].shape
            result = results[cursor]
            cursor += 1
            return result

        previous = self.__dict__.get("_decode_clip")
        had = "_decode_clip" in self.__dict__

        t = time.perf_counter()
        object.__setattr__(self, "_decode_clip", consume)
        try:
            candidate = original(self, z)
        finally:
            if had:
                object.__setattr__(self, "_decode_clip", previous)
            else:
                object.__delattr__(self, "_decode_clip")

        assert cursor == count
        torch.cuda.synchronize(home)
        stitch = time.perf_counter() - t

        if pure:
            print("===== R49 PURE VAE RESULT =====")
            print("DEVICES",len(devices))
            print("CLIPS",count)
            print("SETUP_SECONDS",setup)
            print("COMPUTE_SECONDS",compute)
            print("STITCH_SECONDS",stitch)
            print("PURE_SECONDS",time.perf_counter()-wall)
            print("RETURNED_OUTPUT parallel")
            return candidate

        assert baseline.shape == candidate.shape

        err = candidate.float() - baseline.float()
        rel = (
            torch.linalg.vector_norm(err)
            / torch.linalg.vector_norm(baseline.float()).clamp_min(1e-12)
        ).item()

        exact = (candidate == baseline).float().mean().item()
        maxabs = err.abs().max().item()
        finite = torch.isfinite(candidate).all().item()

        print("===== R48 VAE RESULT =====", flush=True)
        print("DEVICES", len(devices))
        print("CLIPS", count)
        print("SERIAL_SECONDS", serial)
        print("PARALLEL_COMPUTE_SECONDS", compute)
        print("STITCH_SECONDS", stitch)
        print("SETUP_SECONDS", setup)
        print("PARALLEL_TOTAL_SECONDS", setup + compute + stitch)
        print("SPEEDUP_WITH_SETUP", serial / (setup + compute + stitch))
        print("SPEEDUP_WARM", serial / (compute + stitch))
        print("RELATIVE_L2", rel)
        print("EXACT_FRACTION", exact)
        print("MAX_ABS", maxabs)

        accepted = finite and rel <= 0.0001
        print("NUMERICAL_GATE", "PASS" if accepted else "FAIL")
        print("RETURNED_OUTPUT", "parallel" if accepted else "serial", flush=True)

        return candidate if accepted else baseline

    cls._decode = parallel_decode
    print("R48_PARALLEL_VAE_INSTALLED", flush=True)

from collections import defaultdict
import statistics

_install_parallel=install

def install(cls):
    serial_decode=cls._decode
    original_clip=cls._decode_clip

    def layout(self,z):
        r=self.spatial_compression_ratio
        ys,yl,yo=self._split_tiles(
            z.shape[-2]*r,
            self.tile_sample_min_height,
            self.tile_sample_min_overlap_height)
        xs,xl,xo=self._split_tiles(
            z.shape[-1]*r,
            self.tile_sample_min_width,
            self.tile_sample_min_overlap_width)
        return r,ys,yl,yo,xs,xl,xo

    def batched_clip(self,z):
        batch=int(os.environ.get("R52_BATCH","1"))

        if batch==1 or not self.use_tiling:
            return original_clip(self,z)

        r,ys,yl,yo,xs,xl,xo=layout(self,z)
        rows=[[None for _ in xs] for _ in ys]
        groups=defaultdict(list)

        for i,(yp,yn) in enumerate(zip(ys,yl)):
            for j,(xp,xn) in enumerate(zip(xs,xl)):
                tile=z[
                    ...,
                    yp//r:yp//r+yn//r,
                    xp//r:xp//r+xn//r
                ]
                groups[tuple(tile.shape)].append((i,j,tile))

        for entries in groups.values():
            for start in range(0,len(entries),batch):
                block=entries[start:start+batch]

                x=torch.cat([t for _,_,t in block],dim=0)
                y=self.decoder(self.post_quant_conv(x))

                assert y.shape[0]==len(block)*z.shape[0]

                outputs=y.split(z.shape[0],dim=0)

                for (i,j,_),out in zip(block,outputs):
                    rows[i][j]=out

        return self._stitch_tiles(rows,yo,xo)

    cls._decode_clip=batched_clip
    _install_parallel(cls)
    parallel_decode=cls._decode

    def experiment(self,z):
        home=z.device

        def sync():
            torch.cuda.synchronize(home)

        assert self.use_tiling,"Actual VAE tiling disabled"

        r,ys,yl,yo,xs,xl,xo=layout(self,z)

        print("R52_TILE_LAYOUT",
              "rows",len(ys),
              "columns",len(xs),
              "total",len(ys)*len(xs))

        print("R52_TILE_PIXEL_SHAPES",
              [(h,w) for h in yl for w in xl])

        os.environ["R52_BATCH"]="1"

        sync()
        t=time.perf_counter()
        ref=serial_decode(self,z)
        sync()

        serial=time.perf_counter()-t

        print("R52_SERIAL_SECONDS",serial)

        records=[]

        def trial(batch,label):
            os.environ["R49_MODE"]="pure"
            os.environ["R49_GPUS"]="4"
            os.environ["R52_BATCH"]=str(batch)

            sync()
            t=time.perf_counter()

            y=parallel_decode(self,z)

            sync()
            elapsed=time.perf_counter()-t

            assert y.shape==ref.shape

            exact=torch.equal(y,ref)
            finite=torch.isfinite(y).all().item()

            d=y.float()-ref.float()
            rel=(
                torch.linalg.vector_norm(d)/
                torch.linalg.vector_norm(
                    ref.float()
                ).clamp_min(1e-12)
            ).item()

            print("R52_RESULT",label,
                  "batch",batch,
                  "seconds",elapsed,
                  "relative_l2",rel,
                  "exact",exact,
                  "finite",finite,flush=True)

            records.append(
                (label,batch,elapsed,rel,exact,finite)
            )

            del y,d

        try:
            trial(1,"warmup")
            trial(1,"control_A")
            trial(2,"batch2")
            trial(3,"batch3")
            trial(1,"control_B")

            controls=[
                x[2] for x in records
                if x[0].startswith("control")
            ]

            base=statistics.median(controls)

            candidates=[
                x for x in records
                if x[1]>1 and x[4] and x[5]
            ]

            if candidates:
                best=min(candidates,key=lambda x:x[2])
                trial(best[1],"repeat_best")

            print("===== R52 SUMMARY =====")
            print("CONTROL_MEDIAN",base)

            for x in records:
                if x[0]=="warmup":
                    continue
                print("SUMMARY",x[0],
                      "batch",x[1],
                      "seconds",x[2],
                      "speedup_vs_control",base/x[2],
                      "relative_l2",x[3],
                      "exact",x[4])

        except torch.cuda.OutOfMemoryError as e:
            print("R52_BATCH_OOM",str(e),flush=True)
            print("R52_CANDIDATE_NOT_ACCEPTED")

        finally:
            os.environ["R52_BATCH"]="1"

        return ref

    def pure_decode(self,z):
        import hashlib

        raw=z.detach().contiguous().view(torch.uint8)
        digest=hashlib.sha256(
            raw.cpu().numpy().tobytes()
        ).hexdigest()

        print("R53_LATENT_SHA256",digest,flush=True)
        print("R53_LATENT_DTYPE",z.dtype,flush=True)
        print("R53_LATENT_SHAPE",tuple(z.shape),flush=True)

        os.environ["R49_MODE"]="pure"
        os.environ["R49_GPUS"]="4"
        os.environ["R52_BATCH"]="3"

        print("R53_SPATIAL_BATCH",3,flush=True)

        return parallel_decode(self,z)

    cls._decode=pure_decode
    print("R52_SPATIAL_BATCHING_INSTALLED",flush=True)
