#!/usr/bin/env bash
# Deploy docmind to Cloud Run. Run from the repo root on your own machine after `gcloud auth login`.
#
#   PROJECT_ID=my-project REGION=us-central1 ./deploy/deploy.sh            # first time: setup + deploy
#   PROJECT_ID=my-project REGION=us-central1 ./deploy/deploy.sh deploy     # later: rebuild + deploy
#
# It creates: a runtime service account, a Cloud Storage bucket for the index, an Artifact Registry
# repository, and two Cloud Run services (docmind-api and docmind-ui), both scaling to zero.
# Nothing here prints or stores a key: Gemini is reached through Vertex AI with the service account.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-docmind}"
BUCKET="${BUCKET:-${PROJECT_ID}-docmind}"
SA_NAME="docmind-runtime"
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/docmind:$(git rev-parse --short HEAD)"
STEP="${1:-all}"

gcloud config set project "$PROJECT_ID" >/dev/null

setup() {
  echo "==> Enabling APIs"
  gcloud services enable run.googleapis.com aiplatform.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com

  echo "==> Runtime service account with least privilege"
  gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$SA_NAME" --display-name "docmind Cloud Run runtime"
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member "serviceAccount:${SA}" --role roles/aiplatform.user --condition None >/dev/null

  echo "==> Bucket gs://${BUCKET} for the saved index"
  gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 ||
    gcloud storage buckets create "gs://${BUCKET}" --location "$REGION" --uniform-bucket-level-access
  gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
    --member "serviceAccount:${SA}" --role roles/storage.objectAdmin >/dev/null

  echo "==> Artifact Registry repository"
  gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
    gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"

  echo "==> Optional secrets (skipped if absent): docmind-api-token, groq-api-key"
  for secret in docmind-api-token groq-api-key; do
    if gcloud secrets describe "$secret" >/dev/null 2>&1; then
      gcloud secrets add-iam-policy-binding "$secret" \
        --member "serviceAccount:${SA}" --role roles/secretmanager.secretAccessor >/dev/null
    fi
  done
}

secret_flags() {
  local flags=()
  gcloud secrets describe docmind-api-token >/dev/null 2>&1 && flags+=("DOCMIND_API_TOKEN=docmind-api-token:latest")
  gcloud secrets describe groq-api-key >/dev/null 2>&1 && flags+=("GROQ_API_KEY=groq-api-key:latest")
  if ((${#flags[@]})); then
    local IFS=,
    echo "--set-secrets=${flags[*]}"
  fi
}

deploy() {
  echo "==> Building ${IMAGE} with Cloud Build"
  gcloud builds submit --tag "$IMAGE" .

  local env="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=${REGION},GOOGLE_GENAI_USE_VERTEXAI=true"
  env+=",DOCMIND_GCS_BUCKET=${BUCKET},DOCMIND_LLM_PROVIDER=gemini,DOCMIND_EMBEDDING_PROVIDER=gemini"
  local common=(--image "$IMAGE" --region "$REGION" --service-account "$SA"
    --min-instances 0 --cpu 1 --memory 1Gi --timeout 300 --set-env-vars "$env")
  local secrets
  secrets="$(secret_flags)"

  echo "==> Deploying docmind-api"
  # max-instances 1: the FAISS index lives in process memory and is mirrored to GCS, so a single
  # writer keeps it consistent. See docs/architecture.md for the multi-instance upgrade path.
  gcloud run deploy docmind-api "${common[@]}" ${secrets:+"$secrets"} \
    --max-instances 1 --concurrency 20 --allow-unauthenticated

  echo "==> Deploying docmind-ui"
  gcloud run deploy docmind-ui "${common[@]}" ${secrets:+"$secrets"} \
    --max-instances 1 --concurrency 10 --allow-unauthenticated --session-affinity \
    --command streamlit \
    --args "run,app.py,--server.port=8080,--server.address=0.0.0.0,--server.headless=true"

  echo
  echo "API: $(gcloud run services describe docmind-api --region "$REGION" --format 'value(status.url)')"
  echo "UI:  $(gcloud run services describe docmind-ui --region "$REGION" --format 'value(status.url)')"
}

case "$STEP" in
  setup) setup ;;
  deploy) deploy ;;
  all) setup && deploy ;;
  *) echo "usage: $0 [setup|deploy|all]" >&2; exit 2 ;;
esac
