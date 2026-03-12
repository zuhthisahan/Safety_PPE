import sys
import cv2
import numpy as np

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog)
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap
from ppe_engine import PFEDetector

# Worker Thread
class VideoThread(QThread):
    # siganls carry the data(fram) between threads
    
    change_pixmap_signal = pyqtSignal(np.ndarray) # Frame to display
    count_signal = pyqtSignal(dict) # Counts of PPE items detected
    
    def __init__(self, detector):
        super().__init__()
        
        self.detector = detector
        self.run_flag = False # control the flag for the thread
        self.source = 0
        
    def run(self):
        cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW if self.source == 0 else None)
        self.run_flag = True
        
        while self.run_flag:
            ret, frame = cap.read() # ret: boolean if frame is read correctly
            if ret:
                # Prediction
                result = self.detector.predict(frame)
                
                # Get Counts and Annotated Frame
                counts = self.detector.get_counts(result)
                annotated_frame = self.detector.plot_detections(result)
                
                # Send data back to the UI
                self.change_pixmap_signal.emit(annotated_frame)
                self.count_signal.emit(counts)
                
            else:
                if isinstance(self.source, str):
                    break
                # If it's a webcam, wait a moment for it to reconnect
                cv2.waitKey(10)
        cap.release()
        
    def stop(self):
        self.run_flag = False
        self.wait() # wait until the thread is fully stopped
    

# The Main Window
class PPEApp(QMainWindow):
    def __init__(self):
        super().__init__()  
        self.setWindowTitle("PPE Monitor APP")
        self.detector = PFEDetector(model_path='D:/Python/Torch_env/Safety_ppe/runs/detect/ppe_detection_v12/weights/best.pt')     
        
        # UI Setup
        self.init_ui()
        
        # Thread setup
        self.thread = VideoThread(self.detector)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.count_signal.connect(self.update_labels)
        
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout() # main_layout = QVBoxLayout(central_widget); same as setting the setLayout later
            
        # Video display Area
        self.image_label = QLabel(self)
        self.image_label.setStyleSheet("background-color: black; border-radius: 5px;")
        self.image_label.setFixedSize(800, 480)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(self.image_label)
            
        # Counter Dashbord
        stats_layout = QHBoxLayout()
        self.helmet_label = QLabel('Helmets: 0')
        self.jacket_label = QLabel("Vests: 0")
            
        style = "font-size: 18px; font-weight: bold; color: #2c3e50; background: #ecf0f1; border-radius: 10px; padding: 10px;"
        self.helmet_label.setStyleSheet(style)
        self.jacket_label.setStyleSheet(style)
            
        stats_layout.addWidget(self.helmet_label)
        stats_layout.addWidget(self.jacket_label)
        main_layout.addLayout(stats_layout)
            
        # Controls
        btn_layout = QHBoxLayout()
        self.webcam_btn = QPushButton("Live Webcam")
        self.webcam_btn.clicked.connect(self.start_webcam)
        
        self.video_btn = QPushButton("Upload Video")
        self.video_btn.clicked.connect(self.upload_video)
        
        self.image_btn = QPushButton("Process Image")
        self.image_btn.clicked.connect(self.upload_image)
        
        for btn in [self.webcam_btn, self.video_btn, self.image_btn]:
            btn.setHeight = 40
            btn_layout.addWidget(btn)
            
        main_layout.addLayout(btn_layout)
        central_widget.setLayout(main_layout)
            
    # CONVERTING BGR TO QT FORMAT
    def update_image(self, cv_img):
        """Updates the image_label with a new opencv image"""
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)   
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.image_label.width(), self.image_label.height(), Qt.AspectRatioMode.KeepAspectRatio))
                
    def update_labels(self, counts):
        self.helmet_label.setText(f"Helmets: {counts.get('Safety-Helmet', 0)}")
        self.jacket_label.setText(f"Vests: {counts.get('Reflective-Jacket', 0)}")
    
    def start_webcam(self):
        self.thread.stop() # Stop any current process
        self.thread.source = 0
        self.thread.start()

    def upload_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_path:
            self.thread.stop()
            self.thread.source = file_path
            self.thread.start()

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Image Files (*.jpg *.png *.jpeg)")
        if file_path:
            self.thread.stop()
            # For images, we don't need the thread. We can process it directly.
            frame = cv2.imread(file_path)
            result = self.detector.predict(frame)
            counts = self.detector.get_counts(result)
            annotated_frame = self.detector.plot_detections(result)
            
            self.update_image(annotated_frame)
            self.update_labels(counts)
            

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PPEApp()
    window.show()
    sys.exit(app.exec())

    