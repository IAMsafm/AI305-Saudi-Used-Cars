# Upload the project

Repository: https://github.com/IAMsafm/AI305-Saudi-Used-Cars

The repository was initially found with a public visibility setting. The most recent connector check returned HTTP 404, so its current visibility and upload access could not be verified. To enable connector access, open https://github.com/settings/installations/179270716 and add AI305-Saudi-Used-Cars to the selected repositories. Before publishing student IDs, coursework, dataset or screenshots, change it to private in Settings > General > Danger Zone > Change repository visibility. Verify the instructor's rules and dataset redistribution terms. Grant the instructor access.

Open PowerShell inside the extracted AI305_Submission folder. Run the following (Git for Windows is required). The existing README is preserved in Git history; the project README replaces it in the new commit. The clone is placed next to the extracted folder, not inside it.

```powershell
$source = (Get-Location).Path
$dest = Join-Path (Split-Path $source -Parent) 'AI305-GitHub'
git clone https://github.com/IAMsafm/AI305-Saudi-Used-Cars.git $dest
if ($LASTEXITCODE -ne 0) { throw 'Clone failed; check GitHub access or destination folder.' }
Get-ChildItem -LiteralPath $source -Force | Where-Object { $_.Name -ne '.git' } | Copy-Item -Destination $dest -Recurse -Force
Set-Location $dest
git add .
git status
git commit -m "AI305 course project submission"
git push origin main
```

If the destination already exists, use another empty directory name. If you cannot redistribute the dataset, remove it and any raw train/test copies before staging and provide the download instructions instead. If Git is unavailable, use GitHub Desktop or upload the extracted files/folders through GitHub's web interface. Check the final models and Docker files in the repository after upload. Do not upload the signed pledge publicly.

## Email draft
Subject: AI305 Course Project – Final Submission

Dear Dr. [Name],

Please find our AI305 course project submission for lab L01. Our project repository is https://github.com/IAMsafm/AI305-Saudi-Used-Cars.

Best regards,
Abdulmalek Annawom, Abdulaziz Ateeq and Ahmed Bin Hafeez
