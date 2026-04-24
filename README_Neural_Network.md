**Servo Motor Rise Time Prediction — Neural Network**



This project predicts servo motor rise time using a Neural Network model. It improves accuracy by capturing nonlinear relationships between system parameters.



**Features**



* Neural Network (MLP) model
* Nonlinear prediction capability
* High accuracy performance
* Training and testing evaluation
* Visualization of results



**Tech Stack**



* Language: Python
* Libraries: NumPy, Pandas, Scikit-learn, TensorFlow/Keras, Matplotlib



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



**Model Architecture**



* Input Layer: 4 neurons
* Hidden Layer 1: 64 neurons (ReLU)
* Hidden Layer 2: 32 neurons (ReLU)
* Output Layer: 1 neuron



**#Results**



**Training**



* R²: 0.9876
* MAE: 0.9474
* RMSE: 1.5203



**Testing**



* R²: 0.9201
* MAE: 3.3151
* RMSE: 4.2510



**Prerequisites**



Python 3.14.3 installed



**Install Dependencies**



pip install numpy pandas scikit-learn tensorflow matplotlib



**Run the Project**



python neural\_network.py



**Project Structure**



/project

├── main\_nn.py

├── dataset.csv

├── train\_nn.png

├── test\_nn.png

└── README.md



**How It Works**



* Load and pre process dataset
* Encode and scale features
* Build neural network
* Train using Adam optimizer
* Evaluate performance
* Plot predictions





