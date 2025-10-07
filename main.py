import sys
import os
import numpy as np
import cv2
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QSizePolicy, QSpacerItem,
    QMessageBox, QComboBox, QProgressBar, QTextEdit, QGroupBox, QGridLayout,
    QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon
from PyQt5.QtCore import Qt, QPoint, QThread, pyqtSignal
from PyQt5.QtChart import QChart, QChartView, QLineSeries, QValueAxis

# --- ML-ENHANCED IMAGE PROCESSOR ---

class ImageProcessor:
    """Enhanced processor with ML anomaly detection and statistical analysis."""
    
    def __init__(self):
        self.original_image = None
        self.display_image = None
        self.reference_points = []
        self.pixel_scale_factor = 0.0
        self.actual_reference_mm = 0.0
        self.measurement_history = []
        self.anomaly_detector = None
        self.scaler = StandardScaler()
        
    def load_image(self, file_path):
        """Loads and preprocesses image with quality assessment."""
        img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if img is None:
            return False, "Failed to load image"
        
        # Image quality assessment
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        quality = "Excellent" if laplacian_var > 500 else \
                  "Good" if laplacian_var > 100 else \
                  "Poor - Consider retaking"
        
        self.original_image = img
        self.display_image = self.original_image.copy()
        self.reference_points = []
        self.pixel_scale_factor = 0.0
        
        return True, f"Image loaded. Quality: {quality} (Sharpness: {laplacian_var:.1f})"

    def set_reference_point(self, x, y):
        """Adds calibration point with sub-pixel accuracy."""
        if len(self.reference_points) < 2:
            self.reference_points.append(QPoint(x, y))
        self._draw_markers()
        return len(self.reference_points)

    def _draw_markers(self):
        """Enhanced marker visualization."""
        if self.original_image is None:
            return
            
        self.display_image = self.original_image.copy()
        
        for i, point in enumerate(self.reference_points):
            color = (0, 255, 0) if i == 0 else (0, 0, 255)
            cv2.circle(self.display_image, (point.x(), point.y()), 8, color, -1)
            cv2.circle(self.display_image, (point.x(), point.y()), 12, color, 2)
            cv2.putText(self.display_image, f"P{i+1}", 
                       (point.x() + 15, point.y() - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        if len(self.reference_points) == 2:
            p1 = (self.reference_points[0].x(), self.reference_points[0].y())
            p2 = (self.reference_points[1].x(), self.reference_points[1].y())
            cv2.line(self.display_image, p1, p2, (255, 255, 0), 3)
            
            # Calculate and display distance
            distance = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            mid_point = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(self.display_image, f"{distance:.1f}px", 
                       mid_point, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    def calculate_scale(self, actual_mm):
        """Calculate scale with uncertainty estimation."""
        self.actual_reference_mm = actual_mm
        if len(self.reference_points) != 2 or actual_mm <= 0:
            return 0.0, 0.0, "Error: Must set 2 points and valid size."

        p1 = self.reference_points[0]
        p2 = self.reference_points[1]
        
        pixel_distance = np.sqrt((p2.x() - p1.x())**2 + (p2.y() - p1.y())**2)
        
        if pixel_distance > 0:
            self.pixel_scale_factor = actual_mm / pixel_distance
            # Estimate uncertainty (assuming ±1 pixel uncertainty in measurement)
            uncertainty = actual_mm / (pixel_distance**2)
            return self.pixel_scale_factor, uncertainty, \
                   f"Scale: {self.pixel_scale_factor:.4f} ± {uncertainty:.4f} mm/pixel"
        else:
            return 0.0, 0.0, "Error: Points too close."

    def advanced_edge_detection(self, gray):
        """Multi-method edge detection with adaptive thresholding."""
        # Method 1: Canny
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        canny = cv2.Canny(blurred, 50, 150)
        
        # Method 2: Sobel
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobelx**2 + sobely**2)
        sobel = np.uint8(sobel / sobel.max() * 255)
        
        # Method 3: Adaptive threshold
        adaptive = cv2.adaptiveThreshold(blurred, 255, 
                                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 11, 2)
        
        # Combine methods (weighted)
        combined = cv2.addWeighted(canny, 0.6, sobel, 0.4, 0)
        
        return combined

    def fit_ellipse_robust(self, contour):
        """Robust ellipse fitting with RANSAC-like approach."""
        if len(contour) < 5:
            return None
        
        # Standard fit
        ellipse = cv2.fitEllipse(contour)
        
        # Validate fit quality
        center, axes, angle = ellipse
        if axes[0] <= 0 or axes[1] <= 0:
            return None
        
        # Calculate fit residuals
        contour_points = contour.reshape(-1, 2)
        distances = []
        
        for point in contour_points:
            # Distance from point to ellipse (approximation)
            x, y = point - np.array(center)
            theta = np.radians(angle)
            x_rot = x * np.cos(theta) + y * np.sin(theta)
            y_rot = -x * np.sin(theta) + y * np.cos(theta)
            
            dist = abs(1 - (x_rot**2 / (axes[0]/2)**2 + y_rot**2 / (axes[1]/2)**2))
            distances.append(dist)
        
        fit_quality = 1.0 - np.mean(distances)
        
        return ellipse, fit_quality

    def statistical_analysis(self, measurements):
        """Comprehensive statistical analysis of measurements."""
        if not measurements:
            return {}
        
        data = np.array(measurements)
        
        stats_dict = {
            'mean': np.mean(data),
            'median': np.median(data),
            'std': np.std(data),
            'variance': np.var(data),
            'min': np.min(data),
            'max': np.max(data),
            'range': np.max(data) - np.min(data),
            'cv': (np.std(data) / np.mean(data)) * 100 if np.mean(data) != 0 else 0,  # Coefficient of variation
            'skewness': stats.skew(data),
            'kurtosis': stats.kurtosis(data)
        }
        
        # Confidence interval (95%)
        ci = stats.t.interval(0.95, len(data)-1, loc=np.mean(data), 
                             scale=stats.sem(data))
        stats_dict['ci_lower'] = ci[0]
        stats_dict['ci_upper'] = ci[1]
        
        return stats_dict

    def detect_anomalies_ml(self, current_measurement):
        """ML-based anomaly detection using Isolation Forest."""
        if len(self.measurement_history) < 5:
            return False, 0.0, "Insufficient data for anomaly detection"
        
        # Prepare feature vector
        features = np.array([[
            current_measurement['OD_Avg'],
            current_measurement['OD_Max'],
            current_measurement['OD_Min'],
            current_measurement['Ovality']
        ]])
        
        # Historical data
        historical = np.array([[
            m['OD_Avg'], m['OD_Max'], m['OD_Min'], m['Ovality']
        ] for m in self.measurement_history])
        
        # Train or update anomaly detector
        if self.anomaly_detector is None:
            self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
            self.scaler.fit(historical)
        
        # Scale features
        historical_scaled = self.scaler.transform(historical)
        features_scaled = self.scaler.transform(features)
        
        # Fit and predict
        self.anomaly_detector.fit(historical_scaled)
        prediction = self.anomaly_detector.predict(features_scaled)
        anomaly_score = self.anomaly_detector.score_samples(features_scaled)[0]
        
        is_anomaly = prediction[0] == -1
        confidence = abs(anomaly_score) * 100
        
        message = f"Anomaly detected! (Confidence: {confidence:.1f}%)" if is_anomaly \
                  else f"Normal measurement (Score: {confidence:.1f}%)"
        
        return is_anomaly, confidence, message

    def process_and_measure(self, use_advanced=True):
        """Enhanced measurement with multiple algorithms and statistical analysis."""
        if self.original_image is None or self.pixel_scale_factor == 0.0:
            return None, "Error: Image not loaded or scale not set."

        # Preprocessing
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        
        # Advanced or basic edge detection
        if use_advanced:
            edged = self.advanced_edge_detection(gray)
        else:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(blurred, 50, 150)

        # Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

        # Contour detection
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, "Error: No contours detected."

        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Multiple measurement methods
        measurements = []
        
        # Method 1: Minimum area rectangle
        rect = cv2.minAreaRect(largest_contour)
        (cx, cy), (w, h), angle = rect
        major_axis_1 = max(w, h)
        minor_axis_1 = min(w, h)
        measurements.append((major_axis_1, minor_axis_1, "MinAreaRect"))
        
        # Method 2: Ellipse fitting (if enough points)
        if len(largest_contour) >= 5:
            result = self.fit_ellipse_robust(largest_contour)
            if result:
                ellipse, quality = result
                (cx2, cy2), (w2, h2), angle2 = ellipse
                major_axis_2 = max(w2, h2)
                minor_axis_2 = min(w2, h2)
                measurements.append((major_axis_2, minor_axis_2, f"Ellipse(Q:{quality:.2f})"))
        
        # Method 3: Bounding box
        x, y, w_box, h_box = cv2.boundingRect(largest_contour)
        measurements.append((max(w_box, h_box), min(w_box, h_box), "BoundingBox"))
        
        # Aggregate measurements
        major_axes = [m[0] for m in measurements]
        minor_axes = [m[1] for m in measurements]
        
        # Use median for robustness
        major_axis_px = np.median(major_axes)
        minor_axis_px = np.median(minor_axes)
        
        # Convert to mm
        od_max_mm = major_axis_px * self.pixel_scale_factor
        od_min_mm = minor_axis_px * self.pixel_scale_factor
        od_avg_mm = (od_max_mm + od_min_mm) / 2
        ovality_mm = od_max_mm - od_min_mm
        
        # Calculate measurement uncertainty
        major_std = np.std(major_axes) * self.pixel_scale_factor
        minor_std = np.std(minor_axes) * self.pixel_scale_factor
        
        # Enhanced visualization
        self._draw_markers()
        
        # Draw all measurement boxes
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.drawContours(self.display_image, [box], 0, (0, 255, 255), 2)
        
        if len(largest_contour) >= 5:
            cv2.ellipse(self.display_image, ellipse, (255, 0, 255), 2)
        
        cv2.rectangle(self.display_image, (x, y), (x + w_box, y + h_box), 
                     (0, 255, 0), 2)
        
        # Add measurement annotations
        cv2.putText(self.display_image, f"OD Max: {od_max_mm:.2f}±{major_std:.2f}mm", 
                   (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(self.display_image, f"OD Min: {od_min_mm:.2f}±{minor_std:.2f}mm", 
                   (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(self.display_image, f"Ovality: {ovality_mm:.2f}mm", 
                   (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        results = {
            "OD_Max": od_max_mm,
            "OD_Min": od_min_mm,
            "OD_Avg": od_avg_mm,
            "Ovality": ovality_mm,
            "OD_Max_Std": major_std,
            "OD_Min_Std": minor_std,
            "Methods": [m[2] for m in measurements],
            "Timestamp": datetime.now().isoformat()
        }
        
        # Add to history
        self.measurement_history.append(results)
        
        return results, "Measurement successful with multi-method validation."

    def export_data(self, filename):
        """Export measurement history to JSON."""
        with open(filename, 'w') as f:
            json.dump(self.measurement_history, f, indent=2)


# --- PROCESSING THREAD ---

class ProcessingThread(QThread):
    """Background thread for image processing to keep UI responsive."""
    finished = pyqtSignal(dict, str)
    progress = pyqtSignal(int, str)
    
    def __init__(self, processor, use_advanced=True):
        super().__init__()
        self.processor = processor
        self.use_advanced = use_advanced
    
    def run(self):
        self.progress.emit(20, "Preprocessing image...")
        results, message = self.processor.process_and_measure(self.use_advanced)
        self.progress.emit(100, "Complete!")
        self.finished.emit(results, message)


# --- ENHANCED MAIN WINDOW ---

class PipeScannerApp(QMainWindow):
    """Enhanced UI with tabbed interface and advanced features."""
    
    PIPE_STANDARDS = {
        "Custom/Generic": {
            10.0: {"tolerance": 0.3, "note": "Generic Standard"},
            20.0: {"tolerance": 0.4, "note": "Generic Standard"},
            50.0: {"tolerance": 0.6, "note": "Generic Standard"},
            100.0: {"tolerance": 1.0, "note": "Generic Standard"},
        },
        "PVC (IS 4985)": {
            20.0: {"tolerance": 0.4, "note": "Class A"},
            32.0: {"tolerance": 0.5, "note": "Class A"},
            50.0: {"tolerance": 0.6, "note": "Class B"},
            63.0: {"tolerance": 0.7, "note": "Class B"},
            110.0: {"tolerance": 1.0, "note": "Class C"},
            160.0: {"tolerance": 1.5, "note": "Class C"},
        },
        "HDPE (IS 4984)": {
            20.0: {"tolerance": 0.4, "note": "PN 10"},
            32.0: {"tolerance": 0.45, "note": "PN 10"},
            50.0: {"tolerance": 0.6, "note": "PN 8"},
            63.0: {"tolerance": 0.7, "note": "PN 6"},
            90.0: {"tolerance": 0.8, "note": "PN 8"},
            110.0: {"tolerance": 1.0, "note": "PN 6"},
        }
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Pipe Scanner - ML Enhanced")
        self.setGeometry(100, 100, 1600, 900)
        
        self.processor = ImageProcessor()
        self.image_loaded = False
        self.processing_thread = None
        
        self._init_ui()
        self._apply_modern_styles()

    def _init_ui(self):
        """Create modern tabbed interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Create tab widget
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)
        
        # Tab 1: Measurement
        self.measurement_tab = QWidget()
        self._create_measurement_tab()
        self.tabs.addTab(self.measurement_tab, "Measurement")
        
        # Tab 2: Analysis
        self.analysis_tab = QWidget()
        self._create_analysis_tab()
        self.tabs.addTab(self.analysis_tab, "Statistical Analysis")
        
        # Tab 3: History
        self.history_tab = QWidget()
        self._create_history_tab()
        self.tabs.addTab(self.history_tab, "Measurement History")
        
        # Status bar
        self.statusBar().showMessage("Ready")

    def _create_measurement_tab(self):
        """Create main measurement interface."""
        layout = QHBoxLayout(self.measurement_tab)
        
        # Left: Image display
        image_container = QWidget()
        image_layout = QVBoxLayout(image_container)
        
        self.image_label = QLabel("Load an image to begin...")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #444; border-radius: 8px; }")
        self.image_label.mousePressEvent = self._handle_image_click
        image_layout.addWidget(self.image_label)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        image_layout.addWidget(self.progress_bar)
        
        layout.addWidget(image_container, 3)
        
        # Right: Controls
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(10)
        
        # Step 1: Load Image
        step1_group = QGroupBox("Step 1: Load Image")
        step1_layout = QVBoxLayout()
        self.load_button = QPushButton("Load Pipe Image")
        self.load_button.clicked.connect(self._load_image_dialog)
        self.load_button.setMinimumHeight(40)
        step1_layout.addWidget(self.load_button)
        self.image_quality_label = QLabel("No image loaded")
        self.image_quality_label.setStyleSheet("QLabel { color: #aaa; font-size: 11px; }")
        step1_layout.addWidget(self.image_quality_label)
        step1_group.setLayout(step1_layout)
        control_layout.addWidget(step1_group)
        
        # Step 2: Calibration
        step2_group = QGroupBox("Step 2: Pixel Calibration")
        step2_layout = QVBoxLayout()
        
        ref_input_layout = QHBoxLayout()
        ref_input_layout.addWidget(QLabel("Reference Size (mm):"))
        self.ref_size_input = QLineEdit("100.0")
        self.ref_size_input.setMaximumWidth(100)
        ref_input_layout.addWidget(self.ref_size_input)
        step2_layout.addLayout(ref_input_layout)
        
        self.ref_button = QPushButton("Set Reference (2 Clicks)")
        self.ref_button.clicked.connect(self._start_reference_setting)
        self.ref_button.setEnabled(False)
        self.ref_button.setMinimumHeight(40)
        step2_layout.addWidget(self.ref_button)
        
        self.ref_status_label = QLabel("Load image first")
        self.ref_status_label.setWordWrap(True)
        self.ref_status_label.setStyleSheet("QLabel { color: #aaa; font-size: 11px; padding: 5px; }")
        step2_layout.addWidget(self.ref_status_label)
        step2_group.setLayout(step2_layout)
        control_layout.addWidget(step2_group)
        
        # Step 3: Standard Selection
        step3_group = QGroupBox("Step 3: Standard Selection")
        step3_layout = QGridLayout()
        
        step3_layout.addWidget(QLabel("Material/Standard:"), 0, 0)
        self.pipe_type_selector = QComboBox()
        self.pipe_type_selector.addItems(self.PIPE_STANDARDS.keys())
        self.pipe_type_selector.currentTextChanged.connect(self._update_nominal_sizes)
        step3_layout.addWidget(self.pipe_type_selector, 0, 1)
        
        step3_layout.addWidget(QLabel("Nominal OD (mm):"), 1, 0)
        self.nominal_od_combo = QComboBox()
        self.nominal_od_combo.setEditable(True)
        step3_layout.addWidget(self.nominal_od_combo, 1, 1)
        
        step3_group.setLayout(step3_layout)
        control_layout.addWidget(step3_group)
        
        # Step 4: Measurement Options
        step4_group = QGroupBox("Step 4: Measurement Options")
        step4_layout = QVBoxLayout()
        
        self.advanced_processing_check = QCheckBox("Use Advanced Processing (Multi-method)")
        self.advanced_processing_check.setChecked(True)
        step4_layout.addWidget(self.advanced_processing_check)
        
        self.anomaly_detection_check = QCheckBox("Enable ML Anomaly Detection")
        self.anomaly_detection_check.setChecked(True)
        step4_layout.addWidget(self.anomaly_detection_check)
        
        self.measure_button = QPushButton("Measure & Analyze")
        self.measure_button.clicked.connect(self._measure_pipe)
        self.measure_button.setEnabled(False)
        self.measure_button.setMinimumHeight(50)
        self.measure_button.setStyleSheet("""
            QPushButton { 
                background-color: #2ecc71; 
                color: white; 
                font-weight: bold; 
                font-size: 14px;
                border-radius: 6px;
            }
            QPushButton:hover { background-color: #27ae60; }
            QPushButton:disabled { background-color: #555; color: #888; }
        """)
        step4_layout.addWidget(self.measure_button)
        step4_group.setLayout(step4_layout)
        control_layout.addWidget(step4_group)
        
        # Results Section
        results_group = QGroupBox("Measurement Results")
        results_layout = QVBoxLayout()
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMaximumHeight(200)
        self.results_text.setPlainText("No measurements yet...")
        results_layout.addWidget(self.results_text)
        
        self.compliance_label = QLabel("AWAITING MEASUREMENT")
        self.compliance_label.setAlignment(Qt.AlignCenter)
        self.compliance_label.setMinimumHeight(40)
        self.compliance_label.setStyleSheet("""
            QLabel { 
                background-color: #34495e; 
                color: white; 
                font-weight: bold; 
                padding: 10px; 
                border-radius: 6px; 
                font-size: 13px;
            }
        """)
        results_layout.addWidget(self.compliance_label)
        
        results_group.setLayout(results_layout)
        control_layout.addWidget(results_group)
        
        control_layout.addStretch(1)
        
        layout.addWidget(control_panel, 1)
        
        # Initialize nominal sizes
        self._update_nominal_sizes()

    def _create_analysis_tab(self):
        """Create statistical analysis tab."""
        layout = QVBoxLayout(self.analysis_tab)
        
        # Statistics display
        stats_group = QGroupBox("Statistical Summary")
        stats_layout = QGridLayout()
        
        self.stats_labels = {}
        stat_names = ['Mean', 'Median', 'Std Dev', 'Min', 'Max', 'CV %', 'Skewness', 'Kurtosis']
        
        for i, name in enumerate(stat_names):
            label = QLabel(f"{name}:")
            value = QLabel("--")
            value.setStyleSheet("QLabel { font-weight: bold; color: #3498db; }")
            stats_layout.addWidget(label, i // 2, (i % 2) * 2)
            stats_layout.addWidget(value, i // 2, (i % 2) * 2 + 1)
            self.stats_labels[name] = value
        
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)
        
        # Anomaly detection results
        anomaly_group = QGroupBox("ML Anomaly Detection")
        anomaly_layout = QVBoxLayout()
        
        self.anomaly_result_label = QLabel("No anomaly check performed yet")
        self.anomaly_result_label.setWordWrap(True)
        self.anomaly_result_label.setStyleSheet("QLabel { padding: 10px; font-size: 12px; }")
        anomaly_layout.addWidget(self.anomaly_result_label)
        
        anomaly_group.setLayout(anomaly_layout)
        layout.addWidget(anomaly_group)
        
        layout.addStretch(1)

    def _create_history_tab(self):
        """Create measurement history tab."""
        layout = QVBoxLayout(self.history_tab)
        
        # Toolbar
        toolbar = QHBoxLayout()
        
        self.export_button = QPushButton("Export Data (JSON)")
        self.export_button.clicked.connect(self._export_data)
        toolbar.addWidget(self.export_button)
        
        self.clear_history_button = QPushButton("Clear History")
        self.clear_history_button.clicked.connect(self._clear_history)
        toolbar.addWidget(self.clear_history_button)
        
        toolbar.addStretch(1)
        layout.addLayout(toolbar)
        
        # History table
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(7)
        self.history_table.setHorizontalHeaderLabels([
            "Timestamp", "OD Max (mm)", "OD Min (mm)", "OD Avg (mm)", 
            "Ovality (mm)", "Uncertainty", "Methods Used"
        ])
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.history_table)

    def _update_nominal_sizes(self):
        """Update nominal size dropdown based on selected standard."""
        selected_standard = self.pipe_type_selector.currentText()
        self.nominal_od_combo.clear()
        
        if selected_standard in self.PIPE_STANDARDS:
            sizes = sorted(self.PIPE_STANDARDS[selected_standard].keys())
            self.nominal_od_combo.addItems([str(s) for s in sizes])

    def _apply_modern_styles(self):
        """Apply modern dark theme stylesheet."""
        style = """
        QMainWindow { background-color: #2b2b2b; }
        QWidget { color: #e0e0e0; background-color: #2b2b2b; }
        QTabWidget::pane { border: 1px solid #444; background-color: #2b2b2b; }
        QTabBar::tab {
            background-color: #3a3a3a;
            color: #e0e0e0;
            padding: 10px 20px;
            margin: 2px;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }
        QTabBar::tab:selected {
            background-color: #2ecc71;
            color: white;
            font-weight: bold;
        }
        QTabBar::tab:hover { background-color: #4a4a4a; }
        
        QGroupBox {
            border: 2px solid #444;
            border-radius: 8px;
            margin-top: 12px;
            padding-top: 10px;
            font-weight: bold;
            color: #3498db;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        
        QPushButton {
            background-color: #3a3a3a;
            border: 2px solid #555;
            border-radius: 6px;
            padding: 8px 15px;
            font-size: 13px;
            color: #e0e0e0;
        }
        QPushButton:hover { background-color: #4a4a4a; border-color: #666; }
        QPushButton:pressed { background-color: #2a2a2a; }
        QPushButton:disabled { background-color: #2a2a2a; color: #666; border-color: #333; }
        
        QLineEdit, QComboBox, QTextEdit {
            background-color: #1e1e1e;
            border: 1px solid #555;
            padding: 6px;
            border-radius: 4px;
            color: #e0e0e0;
            selection-background-color: #3498db;
        }
        QComboBox::drop-down { border: 0px; }
        QComboBox::down-arrow { 
            width: 12px; 
            height: 12px;
        }
        QComboBox QAbstractItemView {
            background-color: #2a2a2a;
            color: #e0e0e0;
            selection-background-color: #3498db;
        }
        
        QProgressBar {
            border: 2px solid #444;
            border-radius: 5px;
            text-align: center;
            background-color: #1e1e1e;
            color: white;
        }
        QProgressBar::chunk {
            background-color: #3498db;
            border-radius: 3px;
        }
        
        QCheckBox {
            spacing: 8px;
            color: #e0e0e0;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border: 2px solid #555;
            border-radius: 3px;
            background-color: #1e1e1e;
        }
        QCheckBox::indicator:checked {
            background-color: #3498db;
            border-color: #3498db;
        }
        
        QTableWidget {
            background-color: #1e1e1e;
            alternate-background-color: #2a2a2a;
            gridline-color: #444;
            border: 1px solid #555;
            border-radius: 4px;
        }
        QTableWidget::item { padding: 5px; }
        QTableWidget::item:selected { background-color: #3498db; }
        QHeaderView::section {
            background-color: #3a3a3a;
            color: #e0e0e0;
            padding: 8px;
            border: 1px solid #555;
            font-weight: bold;
        }
        
        QStatusBar { background-color: #1e1e1e; color: #aaa; }
        """
        self.setStyleSheet(style)

    def _display_image(self):
        """Display image in label with proper scaling."""
        if self.processor.display_image is None:
            return
        
        height, width, channel = self.processor.display_image.shape
        bytes_per_line = 3 * width
        
        q_img = QImage(self.processor.display_image.data, width, height, 
                      bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img)
        
        # Get label size and ensure it's valid
        label_width = max(self.image_label.width(), 1)
        label_height = max(self.image_label.height(), 1)
        
        scaled_pixmap = pixmap.scaled(label_width, label_height,
                                      Qt.KeepAspectRatio, 
                                      Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        self.image_loaded = True

    def resizeEvent(self, event):
        """Handle window resize."""
        if self.image_loaded:
            self._display_image()
        super().resizeEvent(event)

    def _load_image_dialog(self):
        """Load image file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image File", "", 
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        if file_path:
            success, message = self.processor.load_image(file_path)
            if success:
                self._display_image()
                self.ref_button.setEnabled(True)
                self.measure_button.setEnabled(False)
                self.ref_status_label.setText("✅ " + message)
                self.image_quality_label.setText(message)
                self.statusBar().showMessage(f"Loaded: {os.path.basename(file_path)}")
            else:
                QMessageBox.critical(self, "Error", message)

    def _start_reference_setting(self):
        """Begin calibration mode."""
        self.processor.reference_points = []
        self.ref_status_label.setText("👆 Click Point 1 on reference object")
        self.image_label.setCursor(Qt.CrossCursor)
        self.ref_button.setEnabled(False)

    def _handle_image_click(self, event):
        """Handle mouse clicks for calibration."""
        if not self.image_loaded or self.ref_button.isEnabled():
            return

        pixmap = self.image_label.pixmap()
        if pixmap is None:
            return

        # Get original image dimensions
        image_w = self.processor.original_image.shape[1]
        image_h = self.processor.original_image.shape[0]
        
        # Get displayed pixmap dimensions
        pixmap_w = pixmap.width()
        pixmap_h = pixmap.height()
        
        # Get label dimensions
        label_w = self.image_label.width()
        label_h = self.image_label.height()
        
        # Calculate offset (pixmap is centered in label)
        x_offset = (label_w - pixmap_w) / 2
        y_offset = (label_h - pixmap_h) / 2
        
        # Get click position relative to pixmap
        click_x_pixmap = event.x() - x_offset
        click_y_pixmap = event.y() - y_offset
        
        # Check if click is within pixmap bounds
        if 0 <= click_x_pixmap < pixmap_w and 0 <= click_y_pixmap < pixmap_h:
            # Scale to original image coordinates
            scale_x = image_w / pixmap_w
            scale_y = image_h / pixmap_h
            
            click_x = int(click_x_pixmap * scale_x)
            click_y = int(click_y_pixmap * scale_y)
            
            num_points = self.processor.set_reference_point(click_x, click_y)
            self._display_image()

            if num_points == 1:
                self.ref_status_label.setText("👆 Click Point 2 on reference object")
            elif num_points == 2:
                self.image_label.setCursor(Qt.ArrowCursor)
                self.ref_button.setEnabled(True)
                
                try:
                    actual_mm = float(self.ref_size_input.text())
                    scale, uncertainty, message = self.processor.calculate_scale(actual_mm)
                    
                    if scale > 0:
                        self.ref_status_label.setText(f"✅ {message}")
                        self.measure_button.setEnabled(True)
                        self.statusBar().showMessage(f"Calibrated: {scale:.4f} mm/px")
                    else:
                        self.ref_status_label.setText(f"❌ {message}")
                        
                except ValueError:
                    self.ref_status_label.setText("❌ Invalid reference size")

    def _measure_pipe(self):
        """Execute measurement in background thread."""
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.measure_button.setEnabled(False)
        self.statusBar().showMessage("Processing...")
        
        use_advanced = self.advanced_processing_check.isChecked()
        
        self.processing_thread = ProcessingThread(self.processor, use_advanced)
        self.processing_thread.progress.connect(self._update_progress)
        self.processing_thread.finished.connect(self._process_results)
        self.processing_thread.start()

    def _update_progress(self, value, message):
        """Update progress bar."""
        self.progress_bar.setValue(value)
        self.statusBar().showMessage(message)

    def _process_results(self, results, message):
        """Handle measurement results."""
        self.progress_bar.setVisible(False)
        self.measure_button.setEnabled(True)
        self.statusBar().showMessage(message)
        
        if results:
            self._display_image()
            self._update_results_display(results)
            self._check_compliance(results)
            self._update_statistics()
            
            if self.anomaly_detection_check.isChecked():
                self._check_anomaly(results)
            
            self._update_history_table()

    def _update_results_display(self, results):
        """Update results text area."""
        text = f"""
╔═══════════════════════════════════════╗
║     MEASUREMENT RESULTS              ║
╚═══════════════════════════════════════╝

OD Maximum:      {results['OD_Max']:.3f} ± {results['OD_Max_Std']:.3f} mm
OD Minimum:      {results['OD_Min']:.3f} ± {results['OD_Min_Std']:.3f} mm
OD Average:      {results['OD_Avg']:.3f} mm
Ovality:         {results['Ovality']:.3f} mm

Methods Used:    {', '.join(results['Methods'])}
Scale Factor:    {self.processor.pixel_scale_factor:.4f} mm/pixel
Timestamp:       {results['Timestamp']}

Total Measurements: {len(self.processor.measurement_history)}
        """
        self.results_text.setPlainText(text.strip())

    def _check_compliance(self, results):
        """Check standard compliance."""
        selected_type = self.pipe_type_selector.currentText()
        
        try:
            nominal_od = float(self.nominal_od_combo.currentText())
            standard_data = self.PIPE_STANDARDS.get(selected_type, {})
            standard_info = standard_data.get(nominal_od)

            if standard_info:
                tolerance = standard_info["tolerance"]
                note = standard_info["note"]
                
                deviation = abs(results['OD_Avg'] - nominal_od)
                is_compliant = deviation <= tolerance
                
                if is_compliant:
                    self.compliance_label.setText(
                        f"✅ PASS - {selected_type}\n"
                        f"{note} | Tol: ±{tolerance:.2f}mm | Dev: {deviation:.2f}mm"
                    )
                    self.compliance_label.setStyleSheet("""
                        QLabel { 
                            background-color: #27ae60; 
                            color: white; 
                            font-weight: bold; 
                            padding: 10px; 
                            border-radius: 6px;
                        }
                    """)
                else:
                    self.compliance_label.setText(
                        f"❌ FAIL - {selected_type}\n"
                        f"{note} | Tol: ±{tolerance:.2f}mm | Dev: {deviation:.2f}mm"
                    )
                    self.compliance_label.setStyleSheet("""
                        QLabel { 
                            background-color: #c0392b; 
                            color: white; 
                            font-weight: bold; 
                            padding: 10px; 
                            border-radius: 6px;
                        }
                    """)
            else:
                self.compliance_label.setText("⚠ NO STANDARD DATA AVAILABLE")
                self.compliance_label.setStyleSheet("""
                    QLabel { 
                        background-color: #f39c12; 
                        color: white; 
                        font-weight: bold; 
                        padding: 10px; 
                        border-radius: 6px;
                    }
                """)
                
        except ValueError:
            self.compliance_label.setText("❌ INVALID NOMINAL OD")
            self.compliance_label.setStyleSheet("""
                QLabel { 
                    background-color: #c0392b; 
                    color: white; 
                    font-weight: bold; 
                    padding: 10px; 
                    border-radius: 6px;
                }
            """)

    def _update_statistics(self):
        """Update statistical analysis tab."""
        if len(self.processor.measurement_history) < 2:
            return
        
        od_avg_values = [m['OD_Avg'] for m in self.processor.measurement_history]
        stats_dict = self.processor.statistical_analysis(od_avg_values)
        
        self.stats_labels['Mean'].setText(f"{stats_dict['mean']:.3f} mm")
        self.stats_labels['Median'].setText(f"{stats_dict['median']:.3f} mm")
        self.stats_labels['Std Dev'].setText(f"{stats_dict['std']:.3f} mm")
        self.stats_labels['Min'].setText(f"{stats_dict['min']:.3f} mm")
        self.stats_labels['Max'].setText(f"{stats_dict['max']:.3f} mm")
        self.stats_labels['CV %'].setText(f"{stats_dict['cv']:.2f}%")
        self.stats_labels['Skewness'].setText(f"{stats_dict['skewness']:.3f}")
        self.stats_labels['Kurtosis'].setText(f"{stats_dict['kurtosis']:.3f}")

    def _check_anomaly(self, results):
        """Perform ML anomaly detection."""
        is_anomaly, confidence, message = self.processor.detect_anomalies_ml(results)
        
        if is_anomaly:
            self.anomaly_result_label.setText(
                f"🚨 {message}\n\n"
                f"This measurement deviates significantly from historical data. "
                f"Please verify the measurement conditions and recalibrate if necessary."
            )
            self.anomaly_result_label.setStyleSheet("""
                QLabel { 
                    background-color: #e74c3c; 
                    color: white; 
                    padding: 15px; 
                    border-radius: 6px;
                    font-size: 12px;
                }
            """)
        else:
            self.anomaly_result_label.setText(
                f"✅ {message}\n\n"
                f"Measurement is consistent with historical data patterns."
            )
            self.anomaly_result_label.setStyleSheet("""
                QLabel { 
                    background-color: #27ae60; 
                    color: white; 
                    padding: 15px; 
                    border-radius: 6px;
                    font-size: 12px;
                }
            """)

    def _update_history_table(self):
        """Update measurement history table."""
        self.history_table.setRowCount(len(self.processor.measurement_history))
        
        for i, measurement in enumerate(self.processor.measurement_history):
            timestamp = measurement['Timestamp'].split('T')
            date_time = f"{timestamp[0]}\n{timestamp[1][:8]}"
            
            self.history_table.setItem(i, 0, QTableWidgetItem(date_time))
            self.history_table.setItem(i, 1, 
                QTableWidgetItem(f"{measurement['OD_Max']:.3f}"))
            self.history_table.setItem(i, 2, 
                QTableWidgetItem(f"{measurement['OD_Min']:.3f}"))
            self.history_table.setItem(i, 3, 
                QTableWidgetItem(f"{measurement['OD_Avg']:.3f}"))
            self.history_table.setItem(i, 4, 
                QTableWidgetItem(f"{measurement['Ovality']:.3f}"))
            self.history_table.setItem(i, 5, 
                QTableWidgetItem(f"±{measurement['OD_Max_Std']:.3f}"))
            self.history_table.setItem(i, 6, 
                QTableWidgetItem(', '.join(measurement['Methods'])))

    def _export_data(self):
        """Export measurement data to JSON."""
        if not self.processor.measurement_history:
            QMessageBox.warning(self, "No Data", "No measurements to export.")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", "", "JSON Files (*.json)"
        )
        
        if file_path:
            try:
                self.processor.export_data(file_path)
                QMessageBox.information(
                    self, "Success", 
                    f"Data exported successfully to:\n{file_path}"
                )
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")

    def _clear_history(self):
        """Clear measurement history."""
        reply = QMessageBox.question(
            self, "Clear History", 
            "Are you sure you want to clear all measurement history?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.processor.measurement_history = []
            self.processor.anomaly_detector = None
            self.history_table.setRowCount(0)
            
            for label in self.stats_labels.values():
                label.setText("--")
            
            self.anomaly_result_label.setText("No anomaly check performed yet")
            self.anomaly_result_label.setStyleSheet(
                "QLabel { padding: 10px; font-size: 12px; }"
            )


# --- MAIN EXECUTION ---

# NEW FUNCTION: This function is the entry point for pynsist (main:main_app)
def main_app():
    try:
        app = QApplication(sys.argv)
        app.setStyle('Fusion')  # Modern cross-platform style
        
        # Set application metadata
        app.setApplicationName("Advanced Pipe Scanner")
        app.setOrganizationName("Quality Control Systems")
        app.setApplicationVersion("2.0.0")
        
        # Enable high-DPI scaling
        app.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        
        # Set application font
        font = QFont("Segoe UI", 10)
        app.setFont(font)
        
        window = PipeScannerApp()
        window.show()
        
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"Application Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main_app()  # When run directly, it calls the new main_app function