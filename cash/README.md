```text
cache/
├── boltz2_aff.ckpt
├── boltz2_conf.ckpt
├── ccd.pkl
├── mols.tar
└── mols/
    ├── 000.pkl
    ├── 001.pkl
    ├── ...
    └── ZZZ.pkl
```

You can get these files via the download instructions below：
```bash
export CACHE_DIR=/path/to/Trio-main/cache
mkdir -p "$CACHE_DIR"
cd "$CACHE_DIR"

wget -c -O boltz2_conf.ckpt \
  https://huggingface.co/boltz-community/boltz-2/resolve/6fdef46d763fee7fbb83ca5501ccceff43b85607/boltz2_conf.ckpt

wget -c -O boltz2_aff.ckpt \
  https://huggingface.co/boltz-community/boltz-2/resolve/6fdef46d763fee7fbb83ca5501ccceff43b85607/boltz2_aff.ckpt

wget -c -O mols.tar \
  https://huggingface.co/boltz-community/boltz-2/resolve/6fdef46d763fee7fbb83ca5501ccceff43b85607/mols.tar

wget -c -O ccd.pkl \
  https://huggingface.co/boltz-community/boltz-1/resolve/fcb3013ebb95a949094ebbb0406183653935a638/ccd.pkl

tar -xf mols.tar
```
