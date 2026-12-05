# data/

Datasets are not committed to git. Only this README and folder placeholders are tracked.

- `raw/` — original videos (`IMG_2011.MOV` gold, `IMG_2012.MOV` fail, `IMG_2014.MOV` coach take)
- `processed/` — frames, gold annotations, assembly logs, reports, live dumps

**Reproduce:** copy `/home/ubuntu/akash/Veriproc-data.zip` from the old server
and unzip at the repo root (`unzip Veriproc-data.zip` → `data/raw` +
`data/processed`). Weights stay in `HF_HOME=/home/jl_fs/hf` (rsync separately).
See the README section **Reproduce on a new server**.
