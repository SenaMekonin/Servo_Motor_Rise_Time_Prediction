**Servo Motor Rise Time Prediction — Linear Regression**



This project predicts the rise time of a servo motor using a Linear Regression model. It focuses on building a simple, interpretable machine learning solution for mechatronics applications.





**Features**



* Linear Regression model for prediction
* Data pre processing 
* Training and testing evaluation
* Performance metrics (R², MAE, RMSE)
* Visualization of results



**Tech Stack**



* Language: Python
* Libraries: NumPy, Pandas, Scikit-learn, Matplotlib



**Dataset**



* Total samples: 167
* Training: 133 (80%)
* Testing: 34 (20%)



**Features**



* Motor
* Screw
* Pgain
* Vgain



**Target**



* Rise Time



**Model**



Linear Regression model:



y = β₀ + β₁x₁ + β₂x₂ + β₃x₃ + β₄x₄



**Results**



**Training**



* R²: 0.634
* MAE: 6.908
* RMSE: 8.250



**Testing**



* R²: 0.779
* MAE: 7.407
* RMSE: 8.750





**Prerequisites**



Python 3.14.3 installed



**Install Dependencies**



pip install numpy pandas scikit-learn matplotlib





**Run the Project**



python linear\_regression.py



**Project Structure**



/project

├── main.py

├── dataset.csv

├── train\_regression.png

├── test\_regression.png

└── README.md



**How It Works**



* Load dataset
* Encode categorical variables
* Scale features
* Train Linear Regression model
* Evaluate performance
* Plot results













