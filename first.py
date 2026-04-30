import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np

data = np.array([
    [20, 1],
    [22, 1.2],
    [25, 1.5],
    [30, 2],
    [35, 3],
    [40, 4],
    [45, 5],
    [50, 6]
])

kmeans = KMeans(n_clusters=2)
kmeans.fit(data)

labels = kmeans.labels_

plt.scatter(data[:,0], data[:,1], c=labels)
plt.xlabel("Umur")
plt.ylabel("Pengeluaran")
plt.show()