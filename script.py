import cv2
import os
import numpy as np


class FaceRecognitionPCA:

    def __init__(self, n_components=30):
        """
        Initialise :
        - détecteur Viola-Jones
        - nombre de composantes principales
        - variables internes
        """

        self.n_components = n_components

        # Detecteur Viola-Jones
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.mean = None
        self.eigenvectors = None
        self.projections = []
        self.labels = []


    def detect_face(self, image):
        """
        Entrée : image BGR
        Sortie : visage détecté en gris (100x100)
        """

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        if len(faces) == 0:
            return None, None

        # prendre le plus grand visage
        largest = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (100, 100))

        return face, (x, y, w, h)


    def load_dataset(self, dataset_path):
       

        X = []
        y = []

        for person_name in os.listdir(dataset_path):

            person_folder = os.path.join(dataset_path, person_name)

            if not os.path.isdir(person_folder):
                continue

            for img_name in os.listdir(person_folder):

                img_path = os.path.join(person_folder, img_name)

                image = cv2.imread(img_path)

                if image is None:
                    continue

                face, _ = self.detect_face(image)

                if face is None:
                    continue

                face_vector = face.flatten()

                X.append(face_vector)
                y.append(person_name)

        X = np.array(X)
        y = np.array(y)

        self.labels = y

        return X, y


    def compute_pca(self, X):
        
        #Calcul PCA
        

        # moyenne
        self.mean = np.mean(X, axis=0)

        # centrage
        X_centered = X - self.mean

        # covariance
        covariance = np.cov(X_centered, rowvar=False)

        # valeurs propres
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        # tri décroissant
        idx = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # sélectionner k composantes
        self.eigenvectors = eigenvectors[:, :self.n_components]

        # projections des visages
        self.projections = []

        for face in X_centered:

            proj = np.dot(face, self.eigenvectors)

            self.projections.append(proj)

        self.projections = np.array(self.projections)


    def project(self, face_vector):
        
        #Projection d’un visage dans l’espace PCA
        

        centered = face_vector - self.mean

        projection = np.dot(centered, self.eigenvectors)

        return projection


    def recognize(self, image_path, threshold=3000):
        
        #Reconnaissance faciale
       

        image = cv2.imread(image_path)

        face, rect = self.detect_face(image)

        if face is None:
            return image, None, None, "No Face Detected", None

        face_vector = face.flatten()

        projection = self.project(face_vector)

        distances = []

        for train_proj in self.projections:

            d = np.linalg.norm(projection - train_proj)

            distances.append(d)

        distances = np.array(distances)

        min_index = np.argmin(distances)

        min_distance = distances[min_index]

        predicted_label = self.labels[min_index]

        if min_distance < threshold:
            decision = "Match"
        else:
            decision = "No Match"

        return image, rect, predicted_label, decision, min_distance



# PROGRAMME PRINCIPAL

if __name__ == "__main__":

    dataset_path = "dataset"
    test_image_path = "test.jpg"

    model = FaceRecognitionPCA(n_components=30)

    print("Chargement du dataset...")
    X, y = model.load_dataset(dataset_path)

    print("Calcul PCA...")
    model.compute_pca(X)

    print("Test reconnaissance...")

    image, rect, label, decision, distance = model.recognize(
        test_image_path,
        threshold=3000
    )

    print("Distance minimale :", distance)
    print("Identité prédite :", label)
    print("Décision :", decision)

    if rect is not None:

        x, y, w, h = rect

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"{label} - {decision}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Distance: {distance:.2f}",
            (x, y + h + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    cv2.imshow("Face Recognition PCA", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()