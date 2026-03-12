from ultralytics import YOLO
import cv2

class PFEDetector:
    def __init__(self, model_path, device='cuda'):
        """
        Initializes the Inference Engine.
        Loading the model into VRAM (GPU) happens here.
        """
        
        self.model = YOLO(model_path)
        self.device = device
        self.names = self.model.names # Pre-fetch class names from the model
        
    def predict(self, frame, conf=0.5):
        # We use persist=True to help with tracking in videos
    
        results = self.model.predict(source=frame, conf=conf, device=self.device, verbose=False)
        return results[0]
    
    def get_counts(self, result):
        counts = {"Safety-Helmet": 0, "Reflective-Jacket": 0}
        
        # result.boxes.cls contains the ID of each detected object
        if result.boxes is not None:
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for cls_id in class_ids:
                class_name = self.names[cls_id]
                if class_name in counts:
                    counts[class_name] += 1
        return counts
    
    def plot_detections(self, result):
        return result.plot()
        
        