# Running on Kaggle

## One-time setup
1. Push this repo to GitHub (public, or use a token for private).
2. Accept the Gemma licence on Hugging Face for each model you'll use
   (open the model page while logged in and click "Agree").
3. Create a Hugging Face **read** token (Settings -> Access Tokens).
4. Kaggle: verify your phone number (needed for GPU + internet).

## Each notebook
Settings (right panel): **Accelerator = GPU T4 x2** (code uses one), **Internet = On**.
Add-ons -> Secrets -> add `HF_TOKEN` with your token, and tick it for this notebook.

```python
# Cell 1: get code + packages
!git clone https://github.com/<your-username>/metacog-llm.git
%cd metacog-llm
!pip install -q -U transformers accelerate datasets bitsandbytes
```

```python
# Cell 2: log in to Hugging Face
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login
login(UserSecretsClient().get_secret("HF_TOKEN"))
```

```python
# Cell 3: build question sets (fast, once per session)
!python -m src.data
```

```python
# Cell 4: ALWAYS smoke-test a new model first
!python -m src.smoke_test --model gemma3-1b
```

```python
# Cell 5: real run (resumes automatically if restarted)
!python -m src.run_eval --model gemma3-1b --dataset mmlu --condition direct
```

## Long runs
Use **Save Version -> Save & Run All (Commit)**: it runs in the background
(even with your laptop closed) and keeps the `results/` folder in the
version's **Output** tab. Download the CSVs into your local `results/` folder.
Check your weekly GPU quota on your Kaggle profile.
