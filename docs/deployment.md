# Deployment

**Status: NOT RUN.** These steps have not been tried yet.

You need `models/best.pt`. It is git-ignored and must stay out of GitHub, but it is copied into the Docker image.

## 1. Try it locally
```
docker build -t kinnow .
docker run --rm -p 7860:7860 kinnow
```
Open http://localhost:7860. http://localhost:7860/health should show `"model_loaded": true`.

## 2. Put it online
Any host that runs a Docker image works. The server listens on `PORT` if the host sets it, otherwise 7860.
PyTorch needs a fair amount of memory, so I would start with 2 GB. Check the host's current prices and limits.

**Hugging Face Spaces**
1. Create a Space and choose Docker.
2. Clone the Space into a separate folder. Copy in `app/`, `models/`, `requirements.txt` and `Dockerfile`.
3. Add a `README.md` that starts with:
   ```
   ---
   title: Kinnow condition detector
   sdk: docker
   app_port: 7860
   ---
   ```
4. Run `git lfs track "*.pt"`, commit and push. In a public Space anyone can download the weights.

**Other hosts:** push the image to a container registry and use `/health` as the health check.

## Before sharing the link
There is no login or rate limit. That is fine for a demo, but not for heavy public use.
