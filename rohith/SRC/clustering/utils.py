from sklearn.preprocessing import StandardScaler

def scale_data(data):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    return scaled