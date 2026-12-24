# Phase 5: ship

## What I did
Tests, pinned `requirements.txt`, `Dockerfile`, `docs/deployment.md` and the README.

## Why
- **Pinned versions:** the ones I tested with, on Python 3.14. The Docker image uses the same Python version.
- **CPU PyTorch in Docker:** the default Linux build brings large GPU libraries the app never uses.
- **Tests need no weights or dataset,** so anyone who clones the repo can run them.

## Results
- Tests: 30 passed.
- Docker build: **NOT RUN.** Docker Desktop was not running on this computer.
- Deployment: **NOT RUN.** It needs `best.pt` and your hosting account.

## What you need to do
1. Finish phases 2 and 3 and add `models/best.pt`.
2. Start Docker Desktop, then build and try the image (see `docs/deployment.md`).
3. Deploy, then add the live link and a screenshot to the README.
