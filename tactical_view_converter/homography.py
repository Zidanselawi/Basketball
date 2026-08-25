import numpy as np
import cv2
## we need to transforms the players points based on the detected points and tactical view points
## points -> the players points \\ target -> keypoints in tactical \\ source -> keypoints in the detections

"""
الفكرة الكبيرة (Big Picture) 🧠    

عندك 3 عوالم:   

عالم الفيديو الحقيقي   

   Keypoints للملعب (من موديل)

   Bounding boxes للاعبين  

العالم التكتيكي (Top View)   

ملعب مرسوم بأبعاد ثابتة  

نقاط مرجعية معروفة (self.key_points)  

الجسر بينهم  

  Homography ⛓️
"""


class Homography:
    def __init__(self,source:np.ndarray,target:np.ndarray):
        if source.shape != target.shape:
            raise ValueError('The shape of source & target must be equal')
        ## must have x,y shape
        if source.shape[1] != 2:
            raise ValueError('source and target must be 2D arrays')

        source = source.astype(np.float32)
        target = target.astype(np.float32)

        # homography Model
        self.m,_ = cv2.findHomography(source,target) # The Model Which We Will Use In transform_points Method
        if self.m is None:
            raise ValueError('Homography matrix is None')

    def transform_points(self,points):
        if points.size == 0:
            return points
        if points.shape[1] != 2:
            raise ValueError('points must contain 2D arrays')

        points = points.reshape(-1,1,2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(points,self.m)
        return transformed_points.reshape(-1,2).astype(np.float32)# Return 2D Array


