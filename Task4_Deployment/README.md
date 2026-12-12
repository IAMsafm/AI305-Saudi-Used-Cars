# AI305 Task 4 - Model Deployment
Use the existing fitted MLP regression and SVM Gear_Type classification pipelines. No retraining is needed.
The requirements file pins the scikit-learn version recorded in both serialized models (1.9.1). For reproducibility, run `python -m pip freeze > requirements.txt` in the original training environment after installing Flask, if needed. Use the same Python major/minor version in the Dockerfile as in that environment if it differs from 3.13.

## Windows PowerShell
Start Docker Desktop, then open PowerShell in this folder.

```powershell
docker build -t ai305-cars .
docker run -d --name ai305-cars-api -p 5000:5000 ai305-cars
powershell -ExecutionPolicy Bypass -File .\test_api.ps1
docker logs ai305-cars-api
```

Take evidence screenshots of `docker ps`, both endpoint outputs and `docker logs ai305-cars-api`.
To stop and remove the container: `docker rm -f ai305-cars-api`.

## API
POST /predict-price predicts price in SAR; negative predictions are clipped to zero and flagged. POST /classify predicts Gear_Type without accepting it as a required feature. Both use existing model preprocessing. Input keys must be present, and individual unknown inputs may be null (imputed by the model). This is a local educational API, not a production service.
