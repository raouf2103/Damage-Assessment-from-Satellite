# Create the GitHub repository and push

1. On GitHub: New repository `xbd-damage-assessment` (private), no README (we already have one).
2. Settings > Collaborators: add the five members.
3. In the project folder:

```bash
git init -b main
git add .
git commit -m "Initial project structure"
git remote add origin https://github.com/<user>/xbd-damage-assessment.git
git push -u origin main
```

4. Each teammate: `git clone`, create a branch, commit, push, open a pull request.
