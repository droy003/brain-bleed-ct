# Upload to GitHub

1. Create a GitHub account and install Git.
2. github.com > New repository > name `brain-bleed-ct`. Do not add a README, .gitignore or licence (avoids a push conflict).
3. Unzip, open a terminal inside the folder:

        git init
        git add .
        git status        # confirm: no .dcm, .csv, .pt, kaggle.json
        git commit -m "Brain bleed detection pipeline"
        git branch -M main
        git remote add origin https://github.com/<you>/brain-bleed-ct.git
        git push -u origin main

4. Sign in through the browser prompt, or use a personal access token as the password.
5. Later changes:

        git add .
        git commit -m "Add training results"
        git push

Notebooks: clear image outputs before committing, since they embed dataset images.
If a secret gets pushed, revoke it. Deleting the file does not remove it from history.
