**Probabilistic Rainfall**

Project goal



Predict whether measurable rainfall will occur at a selected San Diego County

rain-gauge location on a specified calendar day.



The final project will compare Random Forest, LightGBM, and XGBoost models and

provide predictions through a FastAPI web application with an interactive map.



Data source



The primary database table is:



\- `rainfall\_data`



Known columns:



\- rainfall - rainfall measurement in inches

\- site\_id - rain-gauge identifier

\- longitude - gauge longitude

\- latitude - gauge latitude

\- qual - data-quality code

\- date - observation date

\- time - observation time



The database is estimated to contain approximately 1.7 billion minute-level rows.



Preliminary data-quality rule



Use observations where:



\- qual = 1 for good data

\- qual = 2 for good edited data



Exclude observations where:



\- qual = 151

\- qual = 152

\- qual = 153



This rule must be validated against the database documentation.



Preliminary target definition



For each site and calendar day:





daily\_rainfall = sum of valid minute-level rainfall measurements

