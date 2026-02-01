**K-Means++ Initialization**

- A smarter initialization that spreads out the initial centroids:
    - First centroid is chosen randomly from the data.
    - Each subsequent centroid is chosen from the remaining data points with a probability proportional to the square of the distance to the nearest existing centroid. 
- Helps avoid poor local minima and speeds up convergence.

##### This is the initialisation used in Sklearn for K-means clustering

```python
def initialize_centroids_kmeans_pp(data, k):
    centroids = []
    centroids.append(random.choice(data))  # Step 1: choose one centroid randomly

    for _ in range(1, k):
        distances = []

        # For each point, find the distance to the closest centroid
        for x in data:
            closest_dist = min((x - c)**2 for c in centroids)
            distances.append(closest_dist)

        # Normalize distances to get probabilities
        total = sum(distances)
        probabilities = [d / total for d in distances]

        # Choose the next centroid based on weighted probability
        next_centroid = random.choices(data, weights=probabilities, k=1)[0]
        centroids.append(next_centroid)

    return centroids
```

```output
First random choice = [9] 
for 1 closest dist to centroid(considering all) is 64 
for 2 closest dist to centroid(considering all) is 49 
for 3 closest dist to centroid(considering all) is 36 
for 4 closest dist to centroid(considering all) is 25 
for 5 closest dist to centroid(considering all) is 16 
for 6 closest dist to centroid(considering all) is 9 
for 7 closest dist to centroid(considering all) is 4 
for 8 closest dist to centroid(considering all) is 1 
for 9 closest dist to centroid(considering all) is 0 
for 10 closest dist to centroid(considering all) is 1 
Element 1 has a prob of 0.3121951219512195 
for getting selected Element 2 has a prob of 0.23902439024390243 
for getting selected Element 3 has a prob of 0.17560975609756097 
for getting selected Element 4 has a prob of 0.12195121951219512 
for getting selected Element 5 has a prob of 0.07804878048780488 
for getting selected Element 6 has a prob of 0.04390243902439024 
for getting selected Element 7 has a prob of 0.01951219512195122 
for getting selected Element 8 has a prob of 0.004878048780487805 
for getting selected Element 9 has a prob of 0.0 
for getting selected Element 10 has a prob of 0.004878048780487805 
for getting selected next centoid is: 4 
for 1 closest dist to centroid(considering all) is 9 
for 2 closest dist to centroid(considering all) is 4 
for 3 closest dist to centroid(considering all) is 1 
for 4 closest dist to centroid(considering all) is 0 
for 5 closest dist to centroid(considering all) is 1 
for 6 closest dist to centroid(considering all) is 4 
for 7 closest dist to centroid(considering all) is 4 
for 8 closest dist to centroid(considering all) is 1 
for 9 closest dist to centroid(considering all) is 0 
for 10 closest dist to centroid(considering all) is 1 
Element 1 has a prob of 0.36 for getting selected 
Element 2 has a prob of 0.16 for getting selected 
Element 3 has a prob of 0.04 for getting selected 
Element 4 has a prob of 0.0 for getting selected 
Element 5 has a prob of 0.04 for getting selected 
Element 6 has a prob of 0.16 for getting selected 
Element 7 has a prob of 0.16 for getting selected 
Element 8 has a prob of 0.04 for getting selected 
Element 9 has a prob of 0.0 for getting selected 
Element 10 has a prob of 0.04 for getting selected 
next centoid is: 2 [9, 4, 2] 
Final centroids: [np.float64(8.5), np.float64(4.5), np.float64(1.5)] 
Clusters: {0: [7, 8, 9, 10], 1: [3, 4, 5, 6], 2: [1, 2]}
```
