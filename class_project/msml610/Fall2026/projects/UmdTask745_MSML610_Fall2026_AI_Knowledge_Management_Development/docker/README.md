# Docker

A self-contained image of the decision-aware QA prototype (`adrqa`). It contains the code, the
offline artefacts rebuilt from the pinned eclipse-edc/Connector commit, the search index, and the
NLI verifier model. At run time it needs no internet and no OpenAI key for the recorded questions.

The course-template `Dockerfile` and notebook tooling are retained unchanged.
The commands below use the dedicated web application image, `Dockerfile.adrqa`.

## What you need

- Docker (Docker Desktop on Windows and macOS, Docker Engine on Linux).
- Internet **while building**: PyPI, the PyTorch CPU index, GitHub, Hugging Face.
- The seed file `adrqa-seed.tar.gz` (about 37 MB), downloaded from Google Drive, see step 1.
- No OpenAI key to build or to run the recorded questions.

Tested on Windows 11 with Docker Desktop, x86-64. Not tested on Apple Silicon or other ARM machines.

## 1. Get the seed file

The seed holds two SQLite caches: the recorded OpenAI answers (`llm.sqlite`) and embeddings
(`embeddings.sqlite`). The build replays them instead of calling OpenAI, which is why it needs no key.
They are too big for git, and the class rules say not to check in large files, so the file is on Google Drive.

1. Download `adrqa-seed.tar.gz` (about 37 MB) from the Research_Class_Projects Drive folder:
   <https://drive.google.com/drive/folders/1f919-48iv0WvT7kufXewNG7-OvqR-XFv>
   (file link: `https://drive.google.com/file/d/1FLYigRFFZXZv8elXx2ipQQ0Ne2rsD9XL/view?usp=sharing`)
2. Save it in this folder, so the path is `docker/adrqa-seed.tar.gz` inside the project folder.
   Do not unpack it.
3. Optional, check the download is intact. The checksum should be `3C5C690CCC350E57DC0A7DCF122CA2A6965BB53B06E104DDFD6B6B5BBF15B20C`:
   - PowerShell: `Get-FileHash docker\adrqa-seed.tar.gz -Algorithm SHA256`
   - Linux or macOS: `sha256sum docker/adrqa-seed.tar.gz`

Download it in a browser rather than with `curl` or `wget`. For a file this size, Google Drive often
returns a web page ("can't scan this file for viruses") instead of the file, and the build then fails
its checksum.

## 2. Build

From this course project directory (the directory containing `Dockerfile.adrqa`):

```
docker build -f Dockerfile.adrqa -t adrqa .
```

The first build installs the packages and rebuilds the offline artefacts, so it takes several
minutes. Later builds reuse Docker's cache. In our test the offline rebuild step took about
3 minutes and the whole build about 4 minutes with the packages already cached.

## 3. Run

```
docker run -d --name adrqa-run -p 127.0.0.1:8610:8610 adrqa
```

Open http://localhost:8610. The container takes up to a minute to load the index. To check it:

```
docker ps --filter name=adrqa-run
```

The status should read `healthy`.

Keep the port numbers the same on both sides (`8610:8610`). The server only accepts the host names
`localhost:8610` and `127.0.0.1:8610`, so another host port gives "forbidden host". Publishing on
`127.0.0.1` keeps the app on your machine; the app has no login.

## 4. Stop, start, remove

Stop or restart an existing container:

```
docker stop adrqa-run
docker start adrqa-run
```

To remove a container before switching execution modes, stop it first:

```
docker stop adrqa-run
docker rm adrqa-run
```

## Asking new questions (live mode)

The default container runs in replay mode without an API key. Recorded questions use the cached
answers and embeddings. A previously unrecorded question may require OpenAI API calls, internet
access, and API credit. To enable live mode, recreate the container; rebuilding the image is not
necessary. Starting an existing container again does not update its environment variables.

If `adrqa-run` already exists, stop and remove it first:

```sh
docker stop adrqa-run
docker rm adrqa-run
```

### Windows PowerShell

Enter your API key at the masked prompt, without any quotation marks:

```powershell
$key = Read-Host "Enter your OpenAI API key" -AsSecureString
$apiKey = [System.Net.NetworkCredential]::new("", $key).Password
```

For an API project using the default OpenAI endpoint:

```powershell
docker.exe run -d --name adrqa-run -p 127.0.0.1:8610:8610 -e "OPENAI_API_KEY=$apiKey" adrqa:latest
```

If your API key belongs to a US regional project, use its required base URL instead. This command
was tested successfully with a US regional key:

```powershell
docker.exe run -d --name adrqa-run -p 127.0.0.1:8610:8610 -e "OPENAI_API_KEY=$apiKey" -e "OPENAI_BASE_URL=https://us.api.openai.com/v1" adrqa:latest
```

Choose the appropriate command, not both. Other regional projects should use the endpoint specified
for that project. Keep the model names unchanged so existing cached entries remain reusable.

### Linux or macOS (Bash)

```bash
read -rsp "Enter your OpenAI API key: " OPENAI_API_KEY; echo
export OPENAI_API_KEY
docker run -d --name adrqa-run -p 127.0.0.1:8610:8610 -e OPENAI_API_KEY adrqa:latest
unset OPENAI_API_KEY
```

For a US regional key, add `-e OPENAI_BASE_URL=https://us.api.openai.com/v1` before `adrqa:latest`.

### Verify live mode

```sh
docker ps --filter name=adrqa-run
docker exec adrqa-run python -c "import os; k=os.getenv('OPENAI_API_KEY',''); print('Live API key configured:', bool(k) and k!='replay-only')"
```

The key check should print `Live API key configured: True`. This verifies the configuration without
printing the key, not whether the key is valid or authorized for a particular model. Open
http://localhost:8610 and try a new question. If you supplied a regional endpoint, verify it with
`docker exec adrqa-run printenv OPENAI_BASE_URL`.

The key is passed at runtime and is never baked into the image. Do not commit it to Git or share
container inspection output that contains environment variables. Docker administrators can inspect
the container environment. Once the container starts, PowerShell users can clear the temporary
variables with `Remove-Variable apiKey,key -ErrorAction SilentlyContinue`.

### Why the image says `OPENAI_API_KEY=replay-only`

`replay-only` is a placeholder, not a real key. The code only reads its caches when a key is set, so
the build and the default run use this value to switch the replay on. During the build the API address
is also pointed at nothing, so a missing cache entry fails the build instead of calling OpenAI. Docker
prints a `SecretsUsedInArgOrEnv` warning for the variable name. The value is not a secret.

## Models must not change

The cache is keyed by the model name and the exact text. The image fixes
`OPENAI_CHAT_MODEL=gpt-5.6-terra` and `OPENAI_EMBEDDING_MODEL=text-embedding-3-large`. Changing them
makes every cache entry a miss, and the build fails.

## Files

| File | Purpose |
| :--- | :------ |
| `../Dockerfile.adrqa` | The image definition. |
| `../requirements.lock.txt` | Pinned Python packages (torch is installed separately from the CPU index). |
| `../Dockerfile.adrqa.dockerignore` | Keeps `.env`, `.cache`, `data` and local files out of the web image build while allowing the downloaded seed archive. |
| `fetch_seed.sh` | Unpacks the seed file and checks its checksum. |
| `../.gitattributes` | Keeps shell scripts and the Dockerfile on LF line endings. |

## Troubleshooting

- **"the seed caches ... were not provided"**: step 1 was skipped, or the file is not at
  `docker/adrqa-seed.tar.gz`. Check the path and the exact file name.
- **A checksum or "not in gzip format" error from the seed step**: the download is not the real file,
  often a Drive web page saved under the same name. Download it again in a browser.
- **Build fails with `APIConnectionError` at `embedding ... chunks`**: the seed does not contain every
  embedding the build needs, for example after the corpus or the chunking changed. Regenerate the seed
  (below).
- **`/bin/bash^M: bad interpreter` or "no such file"**: a Windows checkout turned a script into CRLF.
  `.gitattributes` prevents this on a fresh clone; the build also converts `fetch_seed.sh` itself.
- **"forbidden host"** in the browser: the port numbers differ, see step 3.
- **`401 invalid_api_key` for `replay-only`**: the container is still in replay mode. Recreate it
  with a real key using the live-mode instructions above.
- **`401 incorrect_hostname` / "Please make your request to us.api.openai.com"**: the key belongs
  to a US regional project. Recreate the container with
  `OPENAI_BASE_URL=https://us.api.openai.com/v1`. No build is needed.
- **`docker run` requires at least 1 argument**: ensure the complete run command is on one line and
  ends with `adrqa:latest`.

## Regenerating the seed (maintainers)

Do this only when the cache is missing entries. It spends a few cents of API credit. The key stays in
your local `.env`, which is mounted read-only and never enters an image.

1. Build an image that stops before the rebuild step: a copy of `Dockerfile.adrqa` with the last `RUN`
   (`python -m adrqa build`) and everything after it removed, tagged `adrqa-dbg`.
2. Run the build with the key available, and keep the container:
   `docker run --name adrqa-seedfix -v "<path to project>/.env:/app/.env:ro" adrqa-dbg python -m adrqa build`
3. Copy the caches out: `docker cp adrqa-seedfix:/app/.cache/llm.sqlite .` and
   `docker cp adrqa-seedfix:/app/.cache/embeddings.sqlite .`
4. Pack them: `tar -czf adrqa-seed.tar.gz llm.sqlite embeddings.sqlite`
5. Upload the new file to the Drive folder in place of the old one, update the share link and the
   checksum in step 1 above, and remove the container and the debug image.
6. Revoke or let expire the key you used.
