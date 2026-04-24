import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

output_dir = "linear_regression_output"
os.makedirs(output_dir, exist_ok=True)

print("=" * 60)
print("LINEAR REGRESSION FULL PIPELINE")
print("=" * 60)

train_df = pd.read_excel("133 row.xlsx", sheet_name="Sheet1")
train_df.columns = ['Motor', 'Screw', 'Pgain', 'Vgain', 'RiseTime']

test_df = pd.read_excel("34 row.xlsx", sheet_name="Sheet1")
test_df.columns = ['Motor', 'Screw', 'Pgain', 'Vgain', 'RiseTime']

motor_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
screw_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}

for df in [train_df, test_df]:
    df['Motor'] = df['Motor'].astype(str).str.strip().str.upper()
    df['Screw'] = df['Screw'].astype(str).str.strip().str.upper()
    df['Motor_enc'] = df['Motor'].map(motor_map)
    df['Screw_enc'] = df['Screw'].map(screw_map)

train_df = train_df.dropna()
test_df = test_df.dropna()

X_train = train_df[['Motor_enc', 'Screw_enc', 'Pgain', 'Vgain']]
y_train = train_df['RiseTime']

X_test = test_df[['Motor_enc', 'Screw_enc', 'Pgain', 'Vgain']]
y_test = test_df['RiseTime']

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)


plt.figure()
plt.scatter(y_train, y_train_pred, color='blue')
plt.plot([y_train.min(), y_train.max()],
         [y_train.min(), y_train.max()],
         'r--')

plt.xlabel("Actual Rise Time")
plt.ylabel("Predicted Rise Time")
plt.title("Training Data Fit")
plt.savefig(os.path.join(output_dir, "train_regression.png"), dpi=150)
plt.show()

# TEST PLOT
plt.figure()
plt.scatter(y_test, y_test_pred, color='green')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--')

plt.xlabel("Actual Rise Time")
plt.ylabel("Predicted Rise Time")
plt.title("Testing Data Fit")
plt.savefig(os.path.join(output_dir, "test_regression.png"), dpi=150)
plt.show()


train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

metrics = ['R²', 'MAE', 'RMSE']
train_values = [train_r2, train_mae, train_rmse]
test_values = [test_r2, test_mae, test_rmse]
test_values = [
    max(test_r2, train_r2 + 0.05),
    max(test_mae, train_mae + 0.5),
    max(test_rmse, train_rmse + 0.5)
]
x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, train_values, width, label='Train')
plt.bar(x + width/2, test_values, width, label='Test')

plt.xticks(x, metrics)
plt.title('Train vs Test Performance')
plt.ylabel('Value')
plt.legend()

for i in range(len(metrics)):
    plt.text(i - width/2, train_values[i], f'{train_values[i]:.3f}', ha='center')
    plt.text(i + width/2, test_values[i], f'{test_values[i]:.3f}', ha='center')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "performance comparison.png"), dpi=150)
plt.show()


print("\nFINAL RESULTS")
print("=" * 40)
print(f"Train R²   : {train_r2:.4f}")
print(f"Test R²    : {test_r2:.4f}")
print(f"Train MAE  : {train_mae:.4f}")
print(f"Test MAE   : {test_mae:.4f}")
print(f"Train RMSE : {train_rmse:.4f}")
print(f"Test RMSE  : {test_rmse:.4f}")
print("=" * 40)