# Deploying on Google Cloud

Everything here runs on your machine with your Google account. Nothing in the repository holds a
key: Cloud Run reaches Gemini through Vertex AI with a service account.

## What gets created

| Resource | Name | Cost at demo traffic |
| --- | --- | --- |
| Cloud Run service (API) | `docmind-api`, 1 vCPU, 1 GiB, scales to zero | Inside the free tier |
| Cloud Run service (UI) | `docmind-ui`, same image, Streamlit command | Inside the free tier |
| Cloud Storage bucket | `<project>-docmind`, holds the saved index | Cents per month |
| Artifact Registry repo | `docmind`, holds the image | Free up to 0.5 GB |
| Service account | `docmind-runtime`, Vertex AI user + bucket object admin | Free |
| Vertex AI Gemini calls | `gemini-3.5-flash-lite`, `gemini-embedding-001` | Pay per token, covered by trial credit |

Check current prices on the [Cloud Run](https://cloud.google.com/run/pricing) and
[Vertex AI](https://cloud.google.com/vertex-ai/generative-ai/pricing) pricing pages.

## One-time setup

1. Create or choose a project on the free trial and note its project id.
2. Install the [gcloud CLI](https://cloud.google.com/sdk/docs/install) and sign in:
   `gcloud auth login`.
3. Set a budget alert: Console > Billing > Budgets & alerts > Create budget (for example 500 INR
   with alerts at 50, 90 and 100 percent).
4. Optional: require a token on the API.
   ```bash
   openssl rand -hex 24 | gcloud secrets create docmind-api-token --data-file=-
   ```
5. Optional: keep Groq available in the cloud.
   ```bash
   printf '%s' "$GROQ_API_KEY" | gcloud secrets create groq-api-key --data-file=-
   ```

## Deploy

```bash
PROJECT_ID=your-project REGION=us-central1 ./deploy/deploy.sh          # setup + build + deploy
PROJECT_ID=your-project REGION=us-central1 ./deploy/deploy.sh deploy   # later releases
```

The script prints both service URLs. Then:

```bash
API=https://docmind-api-xxxx.a.run.app
curl $API/health
curl -F "files=@evals/data/northwind_r7_product_spec.pdf" $API/v1/documents
curl -H 'content-type: application/json' -d '{"question":"What is the R7 payload?"}' $API/v1/chat
# with a token: add -H "Authorization: Bearer $(gcloud secrets versions access latest --secret docmind-api-token)"
```

## Continuous deployment

`deploy/cloudbuild.yaml` tests, builds and deploys the API on every push to `main`. Connect it in
Console > Cloud Build > Triggers > Create trigger, choose this GitHub repository, branch `^main$`,
and configuration file `deploy/cloudbuild.yaml`. Grant the Cloud Build service account the
`Cloud Run Admin` and `Service Account User` roles.

## Logs

Console > Cloud Run > docmind-api > Logs, or:

```bash
gcloud run services logs read docmind-api --region $REGION --limit 50
```

Entries are structured JSON with `severity`, so you can filter on fields such as `jsonPayload.tool`.

## Teardown

```bash
gcloud run services delete docmind-api docmind-ui --region $REGION
gcloud storage rm -r gs://$PROJECT_ID-docmind
gcloud artifacts repositories delete docmind --location $REGION
```
