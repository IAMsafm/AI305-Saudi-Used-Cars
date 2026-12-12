$ErrorActionPreference = 'Stop'
$car = @{
    Year = 2018; Engine_Size = 5.7; Mileage = 103000
    Make = 'Chrysler'; Type = 'C300'; Origin = 'Saudi'
    Color = 'Black'; Options = 'Full'; Fuel_Type = 'Gas'
    Gear_Type = 'Automatic'; Region = 'Riyadh'
}
Write-Host 'Regression endpoint:'
Invoke-RestMethod -Uri 'http://localhost:5000/predict-price' -Method Post -ContentType 'application/json' -Body ($car | ConvertTo-Json) | ConvertTo-Json
$car.Remove('Gear_Type')
Write-Host 'Classification endpoint:'
Invoke-RestMethod -Uri 'http://localhost:5000/classify' -Method Post -ContentType 'application/json' -Body ($car | ConvertTo-Json) | ConvertTo-Json
