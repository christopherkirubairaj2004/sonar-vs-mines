import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def main():
    sonar_data = pd.read_csv(
        r"D:\PyCharm 2025.3.2\projects\sonar data.csv",
        header=None
    )

    print("dataset shape:", sonar_data.shape)

    x = sonar_data.drop(columns=[60])
    y = sonar_data[60]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=2
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)

    x_train_prediction = model.predict(x_train)
    training_accuracy = accuracy_score(y_train, x_train_prediction)

    x_test_prediction = model.predict(x_test)
    test_accuracy = accuracy_score(y_test, x_test_prediction)

    print("training accuracy:", training_accuracy)
    print("test accuracy:", test_accuracy)

    input_data = (
        0.0307, 0.0523, 0.0653, 0.0521, 0.0611, 0.0577, 0.0665, 0.0664,
        0.1460, 0.2792, 0.3877, 0.4992, 0.4981, 0.4972, 0.5607, 0.7339,
        0.8230, 0.9173, 0.9975, 0.9911, 0.8240, 0.6498, 0.5980, 0.4862,
        0.3150, 0.1543, 0.0989, 0.0284, 0.1008, 0.2636, 0.2694, 0.2930,
        0.2925, 0.3998, 0.3660, 0.3172, 0.4609, 0.4374, 0.1820, 0.3376,
        0.6202, 0.4448, 0.1863, 0.1420, 0.0589, 0.0576, 0.0672, 0.0269,
        0.0245, 0.0190, 0.0063, 0.0321, 0.0189, 0.0137, 0.0277, 0.0152,
        0.0052, 0.0121, 0.0124, 0.0055
    )

    input_data_as_numpy_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

    prediction = model.predict(input_data_reshaped)

    print("prediction:", prediction)

    if prediction[0] == 'r':
        print("the object is a rock")
    else:
        print("the object is a mine")

if __name__ == "__main__":
    main()
