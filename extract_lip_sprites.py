#!/usr/bin/env python3
"""
Lips to SVG Converter

This script takes the representative viseme face images and converts the lip regions
into clean SVG files with three distinct parts:
1. Mouth interior (dark area)
2. Lower lip
3. Upper lip

Usage:
    python lips_to_svg.py                          # Process all representative faces
    python lips_to_svg.py --input path/to/image.png  # Process single image
    python lips_to_svg.py --smooth 0.01            # Adjust smoothing (lower = smoother)
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
import argparse
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom
import subprocess
import os


class LipsToSVG:
    def __init__(self, smoothing_factor=0.005, preserve_detail=True):
        """
        Initialize the lips to SVG converter
        
        Args:
            smoothing_factor: Controls curve smoothing (0.001-0.02, lower = smoother)
            preserve_detail: If True, uses minimal simplification to preserve lip detail
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,  # Get detailed lip landmarks
            min_detection_confidence=0.5
        )
        self.smoothing_factor = smoothing_factor
        self.preserve_detail = preserve_detail
        
        # MediaPipe lip landmark indices
        # Upper lip: outer contour at top, inner contour at bottom (where it meets mouth)
        self.UPPER_LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
        self.UPPER_LIP_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
        
        # Lower lip: inner contour at top (where it meets mouth), outer at bottom
        self.LOWER_LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
        self.LOWER_LIP_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
        
        # Mouth interior (the dark area visible when mouth is open)
        # This is the inner contour of upper lip to inner contour of lower lip
        self.MOUTH_INTERIOR_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
        self.MOUTH_INTERIOR_LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    
    def extract_landmarks(self, image_path, target_size=(512, 512)):
        """Extract facial landmarks from image, resizing to standard size first"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Resize image to standard size for consistent output
        original_size = image.shape[:2]
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        
        if not results.multi_face_landmarks:
            raise ValueError(f"No face detected in image: {image_path}")
        
        landmarks = results.multi_face_landmarks[0]
        h, w = target_size
        
        # Convert normalized landmarks to pixel coordinates
        points = []
        for landmark in landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            points.append((x, y))
        
        return points, (w, h), image
    
    def get_contour_points(self, landmarks, indices):
        """Get contour points for specific landmark indices"""
        return [landmarks[i] for i in indices]
    
    def simplify_contour(self, points, epsilon_factor=None):
        """Simplify contour using Douglas-Peucker algorithm"""
        if epsilon_factor is None:
            epsilon_factor = self.smoothing_factor
        
        points_array = np.array(points, dtype=np.float32)
        
        # Use much smaller epsilon to preserve detail
        perimeter = cv2.arcLength(points_array, closed=True)
        epsilon = epsilon_factor * perimeter * 0.1  # Much less aggressive simplification
        
        # Simplify
        simplified = cv2.approxPolyDP(points_array, epsilon, closed=True)
        
        return simplified.reshape(-1, 2).tolist()
    
    def calculate_lip_bounds(self, landmarks, padding_ratio=0.2):
        """Calculate tight bounding box around lip area with padding"""
        # Get all lip-related landmarks
        all_lip_indices = (self.UPPER_LIP_OUTER + self.UPPER_LIP_INNER + 
                          self.LOWER_LIP_OUTER + self.LOWER_LIP_INNER +
                          self.MOUTH_INTERIOR_UPPER + self.MOUTH_INTERIOR_LOWER)
        
        lip_points = [landmarks[i] for i in all_lip_indices]
        
        # Find min/max coordinates
        min_x = min(p[0] for p in lip_points)
        max_x = max(p[0] for p in lip_points)
        min_y = min(p[1] for p in lip_points)
        max_y = max(p[1] for p in lip_points)
        
        # Add padding
        width = max_x - min_x
        height = max_y - min_y
        pad_x = width * padding_ratio
        pad_y = height * padding_ratio
        
        crop_x = max(0, min_x - pad_x)
        crop_y = max(0, min_y - pad_y)
        crop_width = width + (2 * pad_x)
        crop_height = height + (2 * pad_y)
        
        return crop_x, crop_y, crop_width, crop_height
    
    def transform_points_to_crop(self, points, crop_x, crop_y):
        """Transform points from original image coordinates to cropped coordinates"""
        return [(p[0] - crop_x, p[1] - crop_y) for p in points]
    
    def points_to_svg_path(self, points, close=True):
        """Convert points to SVG path with smooth curves"""
        if len(points) < 2:
            return ""
        
        # Start path
        path_data = f"M {points[0][0]:.2f},{points[0][1]:.2f}"
        
        # Use cubic Bezier curves for smooth interpolation
        if len(points) > 2:
            for i in range(1, len(points)):
                # Calculate control points for smooth curves
                p0 = points[i - 1]
                p1 = points[i]
                
                # Simple control point calculation
                if i == 1:
                    # First segment
                    path_data += f" L {p1[0]:.2f},{p1[1]:.2f}"
                else:
                    # Smooth curve
                    prev = points[i - 2] if i >= 2 else p0
                    
                    # Control point based on previous direction
                    cx1 = p0[0] + (p0[0] - prev[0]) * 0.3
                    cy1 = p0[1] + (p0[1] - prev[1]) * 0.3
                    cx2 = p1[0] - (p1[0] - p0[0]) * 0.3
                    cy2 = p1[1] - (p1[1] - p0[1]) * 0.3
                    
                    path_data += f" C {cx1:.2f},{cy1:.2f} {cx2:.2f},{cy2:.2f} {p1[0]:.2f},{p1[1]:.2f}"
            
            # Handle closing with smooth curve back to start
            if close:
                # Smooth curve from last point back to first
                p0 = points[-1]
                p1 = points[0]
                prev = points[-2]
                next_pt = points[1]
                
                # Control points for smooth closure
                cx1 = p0[0] + (p0[0] - prev[0]) * 0.3
                cy1 = p0[1] + (p0[1] - prev[1]) * 0.3
                cx2 = p1[0] - (p1[0] - next_pt[0]) * 0.3
                cy2 = p1[1] - (p1[1] - next_pt[1]) * 0.3
                
                path_data += f" C {cx1:.2f},{cy1:.2f} {cx2:.2f},{cy2:.2f} {p1[0]:.2f},{p1[1]:.2f}"
        else:
            # Only 2 points
            path_data += f" L {points[1][0]:.2f},{points[1][1]:.2f}"
            if close:
                path_data += " Z"
        
        return path_data
    
    def create_svg(self, landmarks, image_size, output_path):
        """Create SVG file with three solid, overlapping lip layers"""
        width, height = image_size
        
        # Calculate tight bounding box around lips
        crop_x, crop_y, crop_width, crop_height = self.calculate_lip_bounds(landmarks)
        
        # Extract contours for lips (outer and inner edges)
        upper_outer = self.get_contour_points(landmarks, self.UPPER_LIP_OUTER)
        upper_inner = self.get_contour_points(landmarks, self.UPPER_LIP_INNER)
        lower_outer = self.get_contour_points(landmarks, self.LOWER_LIP_OUTER)
        lower_inner = self.get_contour_points(landmarks, self.LOWER_LIP_INNER)
        
        # Extract mouth interior contours
        mouth_upper = self.get_contour_points(landmarks, self.MOUTH_INTERIOR_UPPER)
        mouth_lower = self.get_contour_points(landmarks, self.MOUTH_INTERIOR_LOWER)
        
        # Simplify all contours
        upper_outer_simple = self.simplify_contour(upper_outer)
        upper_inner_simple = self.simplify_contour(upper_inner)
        lower_outer_simple = self.simplify_contour(lower_outer)
        lower_inner_simple = self.simplify_contour(lower_inner)
        mouth_upper_simple = self.simplify_contour(mouth_upper)
        mouth_lower_simple = self.simplify_contour(mouth_lower)
        
        # Transform all points to cropped coordinate system
        upper_outer_simple = self.transform_points_to_crop(upper_outer_simple, crop_x, crop_y)
        upper_inner_simple = self.transform_points_to_crop(upper_inner_simple, crop_x, crop_y)
        lower_outer_simple = self.transform_points_to_crop(lower_outer_simple, crop_x, crop_y)
        lower_inner_simple = self.transform_points_to_crop(lower_inner_simple, crop_x, crop_y)
        mouth_upper_simple = self.transform_points_to_crop(mouth_upper_simple, crop_x, crop_y)
        mouth_lower_simple = self.transform_points_to_crop(mouth_lower_simple, crop_x, crop_y)
        
        # Create SVG with cropped dimensions
        svg = Element('svg', {
            'xmlns': 'http://www.w3.org/2000/svg',
            'viewBox': f'0 0 {crop_width:.0f} {crop_height:.0f}',
            'width': str(int(crop_width)),
            'height': str(int(crop_height))
        })
        
        # Add definitions for gradients
        defs = SubElement(svg, 'defs')
        
        # Upper lip gradient
        upper_gradient = SubElement(defs, 'linearGradient', {
            'id': 'upperLipGradient',
            'x1': '0%',
            'y1': '0%',
            'x2': '0%',
            'y2': '100%'
        })
        SubElement(upper_gradient, 'stop', {
            'offset': '0%',
            'style': 'stop-color:#d99999;stop-opacity:1'
        })
        SubElement(upper_gradient, 'stop', {
            'offset': '100%',
            'style': 'stop-color:#b87070;stop-opacity:1'
        })
        
        # Lower lip gradient
        lower_gradient = SubElement(defs, 'linearGradient', {
            'id': 'lowerLipGradient',
            'x1': '0%',
            'y1': '0%',
            'x2': '0%',
            'y2': '100%'
        })
        SubElement(lower_gradient, 'stop', {
            'offset': '0%',
            'style': 'stop-color:#f0b0b0;stop-opacity:1'
        })
        SubElement(lower_gradient, 'stop', {
            'offset': '100%',
            'style': 'stop-color:#d99999;stop-opacity:1'
        })
        
        # Layer 1 (bottom): Lower lip - compound path (outer edge + inner edge)
        # Create a proper closed loop that goes: outer contour -> inner contour (reversed) -> back to start
        # Don't duplicate points, and ensure proper connection
        lower_path_points = []
        
        # Add outer contour points
        lower_path_points.extend(lower_outer_simple)
        
        # Add inner contour points in reverse (this creates the "hole")
        # Start from the end of inner contour
        lower_path_points.extend(reversed(lower_inner_simple))
        
        # Build path as one continuous line that closes on itself
        lower_path = "M " + " L ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in lower_path_points) + " Z"
        
        SubElement(svg, 'path', {
            'd': lower_path,
            'fill': 'url(#lowerLipGradient)',
            'id': 'lower-lip',
            'class': 'lower-lip',
            'fill-rule': 'evenodd'
        })
        
        # Layer 2 (middle): Upper lip - compound path (outer edge + inner edge)
        upper_path_points = []
        upper_path_points.extend(upper_outer_simple)
        upper_path_points.extend(reversed(upper_inner_simple))
        
        upper_path = "M " + " L ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in upper_path_points) + " Z"
        
        SubElement(svg, 'path', {
            'd': upper_path,
            'fill': 'url(#upperLipGradient)',
            'id': 'upper-lip',
            'class': 'upper-lip',
            'fill-rule': 'evenodd'
        })
        
        # Layer 3 (top): Mouth interior - the dark gap between lips
        mouth_path_points = []
        mouth_path_points.extend(mouth_upper_simple)
        mouth_path_points.extend(reversed(mouth_lower_simple))
        
        mouth_path = "M " + " L ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in mouth_path_points) + " Z"
        
        SubElement(svg, 'path', {
            'd': mouth_path,
            'fill': '#1a0505',
            'id': 'mouth-interior',
            'class': 'mouth-interior'
        })
        
        # Pretty print XML
        xml_str = minidom.parseString(tostring(svg)).toprettyxml(indent="  ")
        
        # Write to file
        with open(output_path, 'w') as f:
            f.write(xml_str)
        
        print(f"    Saved SVG: {output_path.name}")
    
    def create_png_from_svg(self, svg_path, png_path, target_size=(256, 256)):
        """Convert SVG to PNG preserving aspect ratio"""
        try:
            # Read SVG dimensions from the file
            svg_width, svg_height = self.get_svg_dimensions(svg_path)
            if svg_width is None or svg_height is None:
                # Fallback to target size if we can't read dimensions
                svg_width, svg_height = target_size
            
            # Calculate size that preserves aspect ratio within target_size bounds
            actual_size = self.calculate_aspect_preserving_size(
                svg_width, svg_height, target_size[0], target_size[1]
            )
            
            # Try Inkscape first (best quality)
            if self.convert_with_inkscape(svg_path, png_path, actual_size):
                return True
            # Try ImageMagick as fallback
            elif self.convert_with_imagemagick(svg_path, png_path, actual_size):
                return True
            # Try rsvg-convert as fallback
            elif self.convert_with_rsvg(svg_path, png_path, actual_size):
                return True
            else:
                print(f"    Cannot create PNG - install inkscape, imagemagick, or librsvg2-bin")
                return False
                
        except Exception as e:
            print(f"    PNG conversion failed: {e}")
            return False
    
    def get_svg_dimensions(self, svg_path):
        """Extract width and height from SVG file"""
        try:
            with open(svg_path, 'r') as f:
                content = f.read()
            
            # Look for width and height in the SVG tag
            import re
            width_match = re.search(r'width="(\d+)"', content)
            height_match = re.search(r'height="(\d+)"', content)
            
            if width_match and height_match:
                return int(width_match.group(1)), int(height_match.group(1))
            return None, None
        except:
            return None, None
    
    def calculate_aspect_preserving_size(self, svg_width, svg_height, max_width, max_height):
        """Calculate size that preserves aspect ratio within bounds"""
        # Calculate aspect ratio
        aspect_ratio = svg_width / svg_height
        
        # Try fitting by width first
        new_width = max_width
        new_height = max_width / aspect_ratio
        
        # If height exceeds bounds, fit by height instead
        if new_height > max_height:
            new_height = max_height
            new_width = max_height * aspect_ratio
        
        return (int(new_width), int(new_height))
    
    def convert_with_inkscape(self, svg_path, png_path, size):
        """Convert using Inkscape (best quality)"""
        try:
            cmd = [
                'inkscape',
                '--export-type=png',
                f'--export-filename={png_path}',
                f'--export-width={size[0]}',
                f'--export-height={size[1]}',
                '--export-background-opacity=0',
                str(svg_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"    Saved PNG (Inkscape): {Path(png_path).name}")
                return True
            return False
        except FileNotFoundError:
            return False
    
    def convert_with_imagemagick(self, svg_path, png_path, size):
        """Convert using ImageMagick"""
        try:
            cmd = [
                'convert',
                '-background', 'transparent',
                '-size', f'{size[0]}x{size[1]}',
                str(svg_path),
                str(png_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"    Saved PNG (ImageMagick): {Path(png_path).name}")
                return True
            return False
        except FileNotFoundError:
            return False
    
    def convert_with_rsvg(self, svg_path, png_path, size):
        """Convert using rsvg-convert"""
        try:
            cmd = [
                'rsvg-convert',
                '-w', str(size[0]),
                '-h', str(size[1]),
                '-b', 'transparent',
                '-o', str(png_path),
                str(svg_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"    Saved PNG (rsvg-convert): {Path(png_path).name}")
                return True
            return False
        except FileNotFoundError:
            return False
    
            return False
    
    def create_debug_image(self, resized_image, landmarks, output_path):
        """Create debug image showing detected landmarks"""
        # Use the resized image we already have
        image = resized_image.copy()
        
        # Draw mouth interior landmarks (yellow) - smaller dots
        for idx in self.MOUTH_INTERIOR_UPPER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 1, (0, 255, 255), -1)
        for idx in self.MOUTH_INTERIOR_LOWER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 1, (0, 255, 255), -1)
        
        # Draw upper lip outer (blue)
        for idx in self.UPPER_LIP_OUTER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 2, (255, 0, 0), -1)
        
        # Draw upper lip inner (light blue)
        for idx in self.UPPER_LIP_INNER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 1, (255, 100, 100), -1)
        
        # Draw lower lip outer (green)
        for idx in self.LOWER_LIP_OUTER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 2, (0, 255, 0), -1)
        
        # Draw lower lip inner (light green)
        for idx in self.LOWER_LIP_INNER:
            x, y = landmarks[idx]
            cv2.circle(image, (x, y), 1, (100, 255, 100), -1)
        
        cv2.imwrite(str(output_path), image)
        print(f"    Saved debug image: {output_path.name}")
    
    def process_image(self, image_path, output_dir, create_debug=True, create_png=True, png_size=(256, 256)):
        """Process a single image and create SVG and optionally PNG"""
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  Processing: {image_path.name}")
        
        try:
            # Extract landmarks (now returns resized image too)
            landmarks, image_size, resized_image = self.extract_landmarks(image_path)
            
            # Create SVG
            svg_filename = image_path.stem + ".svg"
            svg_path = output_dir / svg_filename
            self.create_svg(landmarks, image_size, svg_path)
            
            # Create PNG from SVG if requested
            if create_png:
                png_filename = image_path.stem + ".png"
                png_path = output_dir / png_filename
                self.create_png_from_svg(svg_path, png_path, png_size)
            
            # Create debug image if requested
            if create_debug:
                debug_filename = image_path.stem + "_debug.png"
                debug_path = output_dir / debug_filename
                self.create_debug_image(resized_image, landmarks, debug_path)
            
            return True
            
        except Exception as e:
            print(f"    Error: {e}")
            return False
    
    def create_comparison_sheet(self, output_path, results_data):
        """Create a composite SVG showing original images and extracted lips side by side"""
        print(f"\nCreating comparison sheet...")
        
        # Sort by viseme number (extract from filename)
        sorted_results = sorted(results_data, key=lambda x: int(x['filename'].split('_')[2]))
        
        # Layout parameters
        img_width = 512
        img_height = 512
        padding = 20
        row_height = img_height + padding
        col_width = img_width + padding
        
        total_width = col_width * 2 + padding
        total_height = row_height * len(sorted_results) + padding
        
        # Create SVG
        svg = Element('svg', {
            'xmlns': 'http://www.w3.org/2000/svg',
            'xmlns:xlink': 'http://www.w3.org/1999/xlink',
            'viewBox': f'0 0 {total_width} {total_height}',
            'width': str(total_width),
            'height': str(total_height)
        })
        
        # Add background
        SubElement(svg, 'rect', {
            'width': str(total_width),
            'height': str(total_height),
            'fill': '#f5f5f5'
        })
        
        # Add title
        title = SubElement(svg, 'text', {
            'x': str(total_width / 2),
            'y': '30',
            'text-anchor': 'middle',
            'font-size': '24',
            'font-family': 'Arial, sans-serif',
            'font-weight': 'bold',
            'fill': '#333'
        })
        title.text = 'Viseme Extraction Results'
        
        # Process each result
        for i, result in enumerate(sorted_results):
            y_offset = 60 + i * row_height
            
            # Column 1: Original image
            # Embed image as base64
            import base64
            with open(result['image_path'], 'rb') as f:
                img_data = base64.b64encode(f.read()).decode()
            
            SubElement(svg, 'image', {
                'x': str(padding),
                'y': str(y_offset),
                'width': str(img_width),
                'height': str(img_height),
                'xlink:href': f'data:image/png;base64,{img_data}'
            })
            
            # Column 2: SVG lips (embedded)
            # Create a group for the lips SVG
            lips_group = SubElement(svg, 'g', {
                'transform': f'translate({col_width + padding}, {y_offset})'
            })
            
            # Add white background for lips
            SubElement(lips_group, 'rect', {
                'width': str(img_width),
                'height': str(img_height),
                'fill': 'white',
                'stroke': '#ddd',
                'stroke-width': '1'
            })
            
            # Parse and embed the SVG paths from the individual SVG file
            from xml.etree import ElementTree as ET
            lips_svg = ET.parse(result['svg_path'])
            lips_root = lips_svg.getroot()
            
            # Copy defs (gradients)
            for defs in lips_root.findall('.//{http://www.w3.org/2000/svg}defs'):
                svg.append(defs)
            
            # Copy paths
            for path in lips_root.findall('.//{http://www.w3.org/2000/svg}path'):
                lips_group.append(path)
            
            # Add label
            label = SubElement(svg, 'text', {
                'x': str(padding + img_width / 2),
                'y': str(y_offset + img_height + 15),
                'text-anchor': 'middle',
                'font-size': '12',
                'font-family': 'Arial, sans-serif',
                'fill': '#666'
            })
            label.text = result['label']
        
        # Pretty print and save
        xml_str = minidom.parseString(tostring(svg)).toprettyxml(indent="  ")
        with open(output_path, 'w') as f:
            f.write(xml_str)
        
        print(f"  Saved comparison sheet: {output_path}")
    
    def process_all_representatives(self, input_dir="outputs/visemes_representative", 
                                   output_dir="outputs/viseme_svgs", create_debug=True,
                                   create_comparison=True, create_png=True, png_size=(256, 256)):
        """Process all representative face images"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        if not input_path.exists():
            print(f"Input directory not found: {input_dir}")
            print(f"Please run viseme_learner.py first to generate representative faces")
            return
        
        # Create PNG subfolder
        png_output_path = output_path / "pngs" if create_png else None
        if png_output_path:
            png_output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all representative face images
        image_files = list(input_path.glob("representative_face_*.png"))
        
        if not image_files:
            print(f"No representative face images found in {input_dir}")
            return
        
        print(f"Processing {len(image_files)} representative faces...")
        if create_png:
            print(f"Creating PNGs at {png_size[0]}x{png_size[1]} resolution in pngs/ subfolder")
        
        successful = 0
        failed = 0
        results_data = []
        
        for image_file in sorted(image_files):
            # Process to main output directory for SVGs
            if self.process_image_separate_outputs(image_file, output_path, png_output_path, create_debug, create_png, png_size):
                successful += 1
                
                # Collect data for comparison sheet
                svg_filename = image_file.stem + ".svg"
                svg_path = output_path / svg_filename
                
                # Extract viseme info from filename
                parts = image_file.stem.split('_')
                viseme_num = parts[2]
                phonemes = '_'.join(parts[3:]) if len(parts) > 3 else ''
                label = f"Viseme {viseme_num}: {phonemes}"
                
                results_data.append({
                    'filename': image_file.name,
                    'image_path': image_file,
                    'svg_path': svg_path,
                    'label': label
                })
            else:
                failed += 1
        
        print(f"\nProcessing complete!")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"  SVG files: {output_path}")
        
        if create_png and png_output_path:
            png_files = list(png_output_path.glob("*.png"))
            print(f"  PNG files: {png_output_path} ({len(png_files)} files)")
        
        # Create comparison sheet if requested
        if create_comparison and results_data:
            comparison_path = output_path / "viseme_comparison.svg"
            self.create_comparison_sheet(comparison_path, results_data)
    
    def process_image_separate_outputs(self, image_path, svg_output_dir, png_output_dir, create_debug=True, create_png=True, png_size=(256, 256)):
        """Process a single image with separate output directories for SVG and PNG"""
        image_path = Path(image_path)
        svg_output_dir = Path(svg_output_dir)
        svg_output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  Processing: {image_path.name}")
        
        try:
            # Extract landmarks
            landmarks, image_size, resized_image = self.extract_landmarks(image_path)
            
            # Create SVG in main output directory
            svg_filename = image_path.stem + ".svg"
            svg_path = svg_output_dir / svg_filename
            self.create_svg(landmarks, image_size, svg_path)
            
            # Create PNG in PNG subfolder if requested
            if create_png and png_output_dir:
                png_filename = image_path.stem + ".png"
                png_path = png_output_dir / png_filename
                self.create_png_from_svg(svg_path, png_path, png_size)
            
            # Create debug image if requested
            if create_debug:
                debug_filename = image_path.stem + "_debug.png"
                debug_path = svg_output_dir / debug_filename
                self.create_debug_image(resized_image, landmarks, debug_path)
            
            return True
            
        except Exception as e:
            print(f"    Error: {e}")
            return False


def main():
    print("LIPS TO SVG & PNG CONVERTER")
    print("=" * 50)
    
    parser = argparse.ArgumentParser(description='Convert lip images to SVG and PNG')
    parser.add_argument('--input', type=str,
                       help='Process single image file')
    parser.add_argument('--input-dir', type=str, default='outputs/visemes_representative',
                       help='Input directory with representative faces')
    parser.add_argument('--output-dir', type=str, default='outputs/viseme_svgs',
                       help='Output directory for SVG and PNG files')
    parser.add_argument('--smooth', type=float, default=0.005,
                       help='Smoothing factor (0.001-0.02, lower = smoother)')
    parser.add_argument('--no-debug', action='store_true',
                       help='Skip creating debug images')
    parser.add_argument('--no-comparison', action='store_true',
                       help='Skip creating comparison sheet')
    parser.add_argument('--no-png', action='store_true',
                       help='Skip creating PNG files (SVG only)')
    parser.add_argument('--png-size', type=int, nargs=2, default=[256, 256],
                       help='PNG size in pixels (width height), default: 256 256')
    
    args = parser.parse_args()
    
    converter = LipsToSVG(smoothing_factor=args.smooth)
    
    # PNG generation is always available with system tools
    create_png = not args.no_png
    
    if args.input:
        # Process single image
        output_dir = Path(args.output_dir)
        png_size = tuple(args.png_size)
        converter.process_image(args.input, output_dir, 
                              create_debug=not args.no_debug,
                              create_png=create_png, 
                              png_size=png_size)
    else:
        # Process all representatives
        png_size = tuple(args.png_size)
        converter.process_all_representatives(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            create_debug=not args.no_debug,
            create_comparison=not args.no_comparison,
            create_png=create_png,
            png_size=png_size
        )


if __name__ == "__main__":
    main()
