import matplotlib.pyplot as plt
from tensorflow.keras import datasets

# Cargar dataset
(train_images, train_labels), (_, _) = datasets.cifar10.load_data()

# Mostrar primeras 9 imágenes
plt.figure(figsize=(6,6))

for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(train_images[i])
    plt.axis("off")

plt.show()