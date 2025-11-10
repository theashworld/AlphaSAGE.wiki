
runpod machine with image: runpod/pytorch:0.7.2-dev-cu1241-torch240-ubuntu2204

```
cd workspace # runpod

python3.11 -m venv as311

cd as311

source bin/activate

git clone https://github.com/BerkinChen/AlphaSAGE.git

pip install --upgrade pip

pip install pdm

cd AlphaSAGE

pdm install

pip install pyqlib

git clone https://github.com/microsoft/qlib.git && cd qlib

python scripts/get_data.py qlib_data --target_dir ~/AlphaSAGE/data/qlib_data/cn_data --region cn



cd ~/AlphaSAGE/src/data_collection && python fetch_baostock_data.py
```


I increased the number of episodes to 20000 and pool capacity to 75.



Also made a small but important fix to run_adaptive_combination.py



I added the lines: 
```
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)
        if x.size(-2) == x.size(-1):
            x = x + 1e-6 * torch.eye(x.size(-1), device=x.device)
```
before the line 

       ` U, S, Vh = torch.linalg.svd(x, full_matrices=False)`



for stabilizing SVD computation

Modify `QLIB_PATH` in `train_gfn.py`

`python train_gfn.py  --seed 0  --instrument csi300  --pool_capacity 50  --log_freq 500  --update_freq 64  --n_episodes 10000  --encoder_type gnn  --entropy_coef 0.01  --entropy_temperature 1.0  --mask_dropout_prob 1.0  --ssl_weight 1.0 --nov_weight 0.3  --weight_decay_type linear  --final_weight_ratio 0.0`



With this new setup my IC increased from 0.486 to 0.566



I will run some more experiments to see if I can get further improvements.