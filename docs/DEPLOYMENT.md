# CampusQuery AI — Free deployment runbook

## Recommended host

Use **Streamlit Community Cloud** for this Streamlit project. It is free and
integrates directly with GitHub. This is suitable for an educational portfolio
demo, not a guaranteed always-on production service.

Official documentation:
- https://docs.streamlit.io/deploy/streamlit-community-cloud
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

## Important compatibility fix in this patch

The RAG generator reads `GROQ_API_KEY` and `GROQ_MODEL` from environment
variables. Streamlit Community Cloud secrets are exposed through `st.secrets`.
The patched `app.py` bridges the two safely, so the same app supports:
- local `.env` development; and
- Community Cloud secrets configured in the hosting dashboard.

Do not commit `.env` or `.streamlit/secrets.toml`.

## Before pushing to GitHub

1. Apply the Milestone 4 Streamlit patch first.
2. Apply this deployment-readiness patch, replacing `app.py`.
3. Run locally:
   ```powershell
   python -m pip install -r requirements.txt
   python -m pytest -q
   streamlit run app.py
   ```
4. Verify Chat, Dataset, Evaluation and About pages.
5. Confirm `.env` is ignored:
   ```powershell
   git check-ignore .env
   ```
6. Remove generated Python cache folders from the repository:
   ```powershell
   Get-ChildItem -Recurse -Directory -Filter __pycache__ |
     Remove-Item -Recurse -Force
   ```
7. Check the staged file list before committing:
   ```powershell
   git status --short
   ```
   Ensure `.env`, `.streamlit/secrets.toml`, `.venv`, `__pycache__`, and
   `.pytest_cache` are not staged.

The existing FAISS index is small and can be committed with this fixed dataset.
Keep both `artifacts/faiss_index/faq.index` and `metadata.json` together.
If the dataset changes, rebuild the index with `python scripts/build_index.py`
and commit the updated pair.

## GitHub repository

Create or use a repository for CampusQuery AI. A public repository is easiest
for a portfolio demo; a private repository can also be connected to Community
Cloud after authorizing private-repository access.

Push the complete project, including:
- `app.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `src/`
- `data/college_faq.csv`
- `artifacts/faiss_index/`
- `scripts/`
- `tests/`
- `docs/`
- `README.md`

Do not upload `.env`, `.streamlit/secrets.toml`, virtual environments, cache
folders, or API keys.

## Create the free hosted app

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app**.
3. Select the CampusQuery AI repository.
4. Select the production branch (normally `main`).
5. Set the app entrypoint to `app.py`.
6. In **Advanced settings**, choose Python 3.11 to match the project's local
   development environment, if that version is offered.
7. In the **Secrets** field, paste TOML in this format:
   ```toml
   GROQ_API_KEY = "your_new_rotated_groq_key"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
   Use the newly rotated key only. Never put it in GitHub.
8. Deploy and wait for the build to finish.

## Post-deployment acceptance tests

Open the public URL in a private/incognito browser window and verify:

- The landing page loads without requiring a local login.
- Chat question: `When does the central library close?`
  - A concise answer is returned.
  - At least one supporting FAQ record is displayed.
  - The cited record ID and source answer match the dataset.
- Unsupported question: `What is the university's annual revenue?`
  - Exact fallback: `I could not find this information in the provided dataset.`
  - No supporting records are displayed.
- Dataset page loads, shows 100 records and 10 categories, and filtering works.
- Evaluation page runs and produces a downloadable report.
- About page shows the synthetic-dataset disclaimer.
- No API key, traceback, local Windows path, or secret appears in the public UI.

Capture screenshots of each page and keep the public URL in the README.

## Operations and ownership checklist

- **Deployments:** GitHub pushes to the connected branch trigger app updates.
- **Dependency changes:** update `requirements.txt`, test locally, then push.
- **Secrets rotation:** update the app's Secrets settings; never commit the new key.
- **Logs:** inspect Community Cloud app logs when a build or runtime fails.
- **Rebuild index:** whenever the source CSV changes, rebuild and commit both FAISS
  index files together.
- **Recovery:** fix the code/configuration, push a commit, and inspect the new
  deployment logs. Reboot the app from its workspace if needed.
- **Costs:** hosting is free on the Community Cloud free service. Groq API use
  is a separate external dependency and is subject to Groq's current free-tier
  availability, rate limits, and model policies. Monitor usage in Groq Console.

## Known free-hosting trade-offs

- Free hosting is not a production uptime guarantee; apps can become unavailable
  or take longer to start after inactivity or resource recycling.
- The embedding model must be downloaded/cached by the cloud runtime, so the
  first cold start can be slower than subsequent requests.
- Groq requests require network access and a valid API key; if Groq is unavailable
  or rate-limited, answer generation will fail even if retrieval is healthy.
- No custom domain, database, user authentication, backups, or always-on SLA is
  assumed by this deployment plan.
- The included Northstar Institute FAQ is synthetic and must be identified as
  such in the app and README.

## Final status rule

Do not call the app "deployed successfully" until the public URL has passed the
post-deployment acceptance tests above. A successful build alone is not enough.
