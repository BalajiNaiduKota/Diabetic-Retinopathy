# Diabetic Retinopathy Detection – Django project

## Run it

```bash
cd dr_project
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

python manage.py migrate
python manage.py createsuperuser          # for /admin/
python manage.py create_demo_user demo demo123   # ready-to-use activated login
python manage.py runserver
```

Open http://127.0.0.1:8000/

## Accounts
Self-registered users start as **waiting**. Activate them in `/admin/` → *User accounts* →
select users → action **Activate selected users**. (`create_demo_user` skips this step.)

## Data & model
See `media/dataset/README.txt` for the folder layout. The Train page saves the model to
`media/model/edrdcm_squeezenet_cpu_final.pth`, which Evaluation and Predict load.
Without a dataset/model the pages show a friendly message instead of crashing.

## Pages
| URL | Purpose |
|---|---|
| `/` | Landing page |
| `/login/`, `/register/`, `/logout/` | Session-based auth (`UserAccount` model) |
| `/home/` | Dashboard |
| `/dataset-analysis/` | EDA plots + preprocessing stages |
| `/train/` | WOA hyper-parameter search + training (runs in the request; slow on CPU) |
| `/model-evaluation/` | Live evaluation, confusion matrix, ROC, PR |
| `/predict/` | Upload a fundus image → DR grade |
| `/evaluation/` → `/evaluation/result/` | Pre-computed reports from `media/evalution/` |

## Layout
- `dr_app/views.py` – auth + thin views
- `dr_app/dr_ml.py` – shared preprocessing, model, prediction
- `dr_app/dr_eda.py`, `dr_trainer.py`, `dr_evaluator.py` – your analysis/training/evaluation code
