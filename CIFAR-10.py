
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder , StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import Perceptron    # Used for simple linear classification tasks.

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.models import Sequential     # Sequential lets you build a neural network layer-by-layer in Keras.

from tensorflow.keras.layers import Dense     #Dense makes the final predictions
from tensorflow.keras.layers import Conv2D     # Conv2D extracts features
from tensorflow.keras.layers import Flatten    # Flatten reshapes them

from tensorflow.keras.layers import MaxPooling2D     # MaxPooling2D reduces size
from tensorflow.keras.layers import Dropout          # Dropout prevents overfitting

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.utils import image_dataset_from_directory
import tensorflow as tf

train_ds = image_dataset_from_directory(
    r"c:\Users\shehr\shehroz,html\train",
    image_size=(32, 32),
    batch_size=64,
    label_mode="categorical"
)
test_ds = image_dataset_from_directory(
    r"c:\Users\shehr\shehroz,html\test", 
    image_size=(32, 32), 
    batch_size=64
)



for images, labels in train_ds.take(1):
    print(images.shape)    # (64, 32, 32, 3)
    print(images.dtype)    # float32
    plt.figure(figsize=(8, 8))
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(train_ds.class_names[labels[i].numpy().argmax()])
        plt.axis("off")
    plt.show()

# info() ki jagah
print(len(train_ds) * 64)   # approx total images (~50000)


train_ds = image_dataset_from_directory(r"c:\Users\shehr\shehroz,html\train", image_size=(32,32), batch_size=64, label_mode="int", shuffle=False)
class_names = train_ds.class_names
train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.uint8), y))
test_ds  = image_dataset_from_directory(r"c:\Users\shehr\shehroz,html\test",  image_size=(32,32), batch_size=64, label_mode="int", shuffle=False)

X_train = np.concatenate([x.numpy() for x, y in train_ds])
y_train = np.concatenate([y.numpy() for x, y in train_ds])
X_test  = np.concatenate([x.numpy() for x, y in test_ds])
y_test  = np.concatenate([y.numpy() for x, y in test_ds])


X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32") / 255.0


y_train_cat = to_categorical(y_train, 10)
y_test_cat  = to_categorical(y_test, 10)


perceptron = Sequential([
    Flatten(input_shape=(32, 32, 3)),
    Dense(10, activation="softmax")
])


perceptron.compile(optimizer="sgd", loss="categorical_crossentropy", metrics=["accuracy"])
history_percp = perceptron.fit(X_train, y_train_cat, epochs=5, batch_size=32,
                               validation_data=(X_test, y_test_cat), verbose=1)

acc_percp = perceptron.evaluate(X_test, y_test_cat, verbose=0)[1]
print(acc_percp)


ann = Sequential([
    Flatten(input_shape=(32,32,3)),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])
     

ann.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
     

history_ann = ann.fit(X_train, y_train_cat, epochs=5, batch_size=32, validation_data=(X_test, y_test_cat), verbose=1)

acc_ann = ann.evaluate(X_test, y_test_cat, verbose=0)[1]
     

print(acc_ann)

cnn = Sequential([
    Conv2D(32, kernel_size=(3,3), activation="relu", input_shape=(32,32,3)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, kernel_size=(3,3), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")
])
     

cnn.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
     

history_cnn = cnn.fit(X_train, y_train_cat, epochs=5, batch_size=32, validation_data=(X_test, y_test_cat), verbose=1)
acc_cnn = cnn.evaluate(X_test, y_test_cat, verbose=0)[1]
print(acc_cnn)

def plot_training(history, title):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label="Train")
    plt.plot(history.history['val_accuracy'], label="Val")
    plt.title(f"{title} Accuracy")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label="Train")
    plt.plot(history.history['val_loss'], label="Val")
    plt.title(f"{title} Loss")
    plt.legend()
    plt.show()
     
plot_training(history_percp, "Perceptron")

plot_training(history_ann, "ANN")

plot_training(history_cnn, "CNN")

plt.figure(figsize=(10,6))
plt.plot(history_percp.history['val_accuracy'], label="Perceptron")
plt.plot(history_ann.history['val_accuracy'], label="ANN")
plt.plot(history_cnn.history['val_accuracy'], label="CNN")
plt.title("Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Val Accuracy")
plt.legend()
plt.show()



def show_side_by_side(models, model_names, X, y_true, class_names, n=5):
    idxs = np.random.choice(len(X), n, replace=False)
    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(idxs):
        plt.subplot(2, n, i+1)
        plt.imshow(X[idx])                      
        plt.axis("off")
        plt.title(f"True: {class_names[y_true[idx]]}")
        img = X[idx].reshape(1, 32, 32, 3)
        preds = [class_names[np.argmax(m.predict(img, verbose=0))] for m in models]
        plt.subplot(2, n, n+i+1)
        plt.axis("off")
        plt.title("\n".join(f"{name}: {p}" for name, p in zip(model_names, preds)))
    plt.tight_layout()
    plt.show()

show_side_by_side([perceptron, ann, cnn], ["Perceptron", "ANN", "CNN"], X_test, y_test, class_names, 5)



final_accs = [acc_percp*100, acc_ann*100, acc_cnn*100]
models = ["Perceptron", "ANN", "CNN"]

plt.figure(figsize=(8,6))
bars = plt.bar(models, final_accs, color=['#ff9999','#66b3ff','#99ff99'])
plt.title("Final Test Accuracy Comparison")
plt.ylabel("Accuracy (%)")
for bar, acc in zip(bars, final_accs):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()-1, f"{acc:.2f}%",
             ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.ylim(0, 100)
plt.show()

import joblib
cnn.save("cnn_cifar10.keras")
joblib.dump(class_names, "class_names.pkl")   

