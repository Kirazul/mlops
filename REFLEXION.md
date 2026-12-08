# Reflection

## TP3 - Experiment tracking with MLflow

1. **What is the best model? Can you prove it?**
   Yes. Each attempt is saved as an MLflow run with its parameters and metrics.
   Sorting the runs by F1 (in the MLflow UI or with `search_runs`) shows that
   `essai-1` and `essai-3` are the best models (F1 = 0.889), while `essai-2` is
   the weakest one (F1 = 0.333).

2. **Can you give back exactly the model from Essai 1?**
   Yes. Every run keeps its own model artifact.
   `mlflow.sklearn.load_model("runs:/<run_id>/model")` reloads exactly the model
   of the chosen run, without retraining.

3. **Can a classmate reproduce your work on another machine?**
   Partly. The code is versioned with Git, and each run stores its parameters
   and the versions of the libraries used. A fully identical environment would
   require Docker (TP5-6).

## TP5 - Docker and Docker Compose

1. **Image vs container?**
   An image is a frozen, read-only template (system + libraries + code + model).
   A container is a running process started from an image, with its own isolated
   file system. One image can start many containers.

2. **Why copy `requirements.txt` and install before copying `app.py`?**
   Each Dockerfile instruction is a cached layer. Libraries rarely change while
   the code changes often: installing them first means a code change only
   rebuilds the last layers, not the slow `pip install`.

3. **What if `-p` is forgotten in `docker run`?**
   The API runs but only inside the container network: port 8000 is not
   published on the host, so `localhost:8000` is unreachable.

4. **Why `http://mlflow:5000` instead of `http://localhost:5000` in Compose?**
   Inside a container, `localhost` is the container itself. Compose puts the
   services on a shared network where each service name is a DNS name, so the
   API reaches the MLflow server through `mlflow`.

5. **`docker compose down` vs `docker compose down -v`?**
   `down` removes containers and the network but keeps the named volume
   `mlflow-data` (the registry and the champion survive). `down -v` also deletes
   the volume, so the registry is lost.

6. **Why keep the model out of Git while the Dockerfile is in it?**
   The Dockerfile is source code describing how to build and run the project.
   The `model/` folder is a binary artifact that can be regenerated
   (`exporter_modele.py`); binaries bloat the history and do not diff.

7. **Why work on `tp5-docker-compose` instead of `develop`?**
   `develop` must always hold a complete, working version. Work in progress
   stays isolated on the TP branch and is merged only once validated.

## TP6 - CI/CD with GitHub Actions and Jenkins

1. **CI vs CD?**
   Continuous integration checks every push automatically (install, train,
   test, build). Continuous delivery goes one step further and delivers the
   validated result: here the Docker image is published to a registry (GHCR).

2. **Why does the pipeline train the model instead of taking it from Git?**
   `model/` is ignored by Git and the runner is a fresh machine that only has
   the repository. Training with a fixed `random_state` rebuilds the same model
   every time, without storing binaries in Git.

3. **What is `needs: tests` for?**
   The `image` job only starts if the `tests` job succeeded. A failing test
   (like the deliberate `"ko"`) means no image is built or published.

4. **Why publish only from `develop`?**
   `develop` holds the validated, merged version. TP branches are work in
   progress: they are built and tested, but their images must not replace the
   published one.

5. **Why can't GitHub call `http://localhost:8080`, and what does ngrok do?**
   `localhost` only exists on my computer; GitHub's servers cannot reach it.
   ngrok opens a tunnel and gives a public HTTPS address that forwards to the
   local port 8080 (Jenkins).

6. **What is a webhook and why is it better than polling?**
   A webhook is an HTTP POST that GitHub sends to Jenkins as soon as a push
   happens. The build starts immediately, and no requests are wasted checking
   for changes every five minutes.

7. **Why is the GitHub token stored in Credentials, not in the Jenkinsfile?**
   The Jenkinsfile is versioned and public in the repository. Credentials are
   stored encrypted by Jenkins, injected only at runtime with `withCredentials`,
   and masked (`****`) in the logs.

8. **Why mount the Docker socket in the Jenkins container, and what is the risk?**
   Jenkins has no Docker engine of its own; through `/var/run/docker.sock` it
   uses the host engine to run `docker build` and `docker push`. The risk: any
   pipeline gets full control of the host's Docker (and runs as root here), so
   only trusted pipelines must run.

9. **Two differences between GitHub Actions and Jenkins.**
   GitHub Actions runs on GitHub's cloud runners with nothing to install and is
   triggered natively; Jenkins runs on our own server, must be installed and
   maintained, and needs a webhook with a public address. Pipelines are written
   in YAML (`ci.yml`) for Actions and in Groovy (`Jenkinsfile`) for Jenkins.
