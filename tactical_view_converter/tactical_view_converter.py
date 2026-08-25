from copy import deepcopy
import sys
import numpy as np
import cv2
sys.path.append('../')
from .homography import Homography
from utils import measure_distance,get_foot_position
class TacticalViewConverter:
    def __init__(self,court_image_path):
        self.court_image_path = court_image_path
        self.width = 300
        self.height = 161

        self.actual_width_in_meters = 28
        self.actual_height_in_meters = 15

        self.key_points = [
            # left edge
            (0, 0),
            (0, int((0.91 / self.actual_height_in_meters) * self.height)),
            (0, int((5.18 / self.actual_height_in_meters) * self.height)),
            (0, int((10 / self.actual_height_in_meters) * self.height)),
            (0, int((14.1 / self.actual_height_in_meters) * self.height)),
            (0, int(self.height)),

            # Middle line
            (int(self.width / 2), self.height),
            (int(self.width / 2), 0),

            # Left Free throw line
            (int((5.79 / self.actual_width_in_meters) * self.width),
             int((5.18 / self.actual_height_in_meters) * self.height)),
            (int((5.79 / self.actual_width_in_meters) * self.width),
             int((10 / self.actual_height_in_meters) * self.height)),

            # right edge
            (self.width, int(self.height)),
            (self.width, int((14.1 / self.actual_height_in_meters) * self.height)),
            (self.width, int((10 / self.actual_height_in_meters) * self.height)),
            (self.width, int((5.18 / self.actual_height_in_meters) * self.height)),
            (self.width, int((0.91 / self.actual_height_in_meters) * self.height)),
            (self.width, 0),

            # Right Free throw line
            (int(((self.actual_width_in_meters - 5.79) / self.actual_width_in_meters) * self.width),
             int((5.18 / self.actual_height_in_meters) * self.height)),
            (int(((self.actual_width_in_meters - 5.79) / self.actual_width_in_meters) * self.width),
             int((10 / self.actual_height_in_meters) * self.height)),
        ]

    # Valid If Any of Court Point IS not In The Right Position
    """تنظيف الـ keypoints الخاطئة الناتجة من موديل الكشف
    لكل فريم:

نجيب النقاط المكتشفة فعلاً (kp > 0)   

نختار نقطة i    

نقارن نسب المسافات بينها وبين نقطتين ثانيات    

المقارنة تكون بين:    

النسبة في الصورة الحقيقية    

النسبة في الخريطة التكتيكية    
    
    """
    def validate_keypoints(self,keypoints_list):
        keypoints_list = deepcopy(keypoints_list)
        ## loop over keypoint one kp at the time
        for frame_idx ,frame_keypoints in enumerate(keypoints_list):
            frame_keypoints = frame_keypoints.xy.tolist()[0]

            detected_indicies = [i for i,kp in enumerate(frame_keypoints) if kp[0] > 0 and kp[1]>0]## that mean these kp are valid in this frame  'detected' cuz camera angle ,if not detected will be zero

            if len(detected_indicies) < 3:
                continue

            invalid_keypoints = []

            for i in detected_indicies:
                ## skip keypoints (0,0)
                ## that mean these kp are valid in this frame  'detected' cuz camera angle ,if not detected will be zero
                if frame_keypoints[i][0] == 0 and frame_keypoints[i][1] == 0:
                    continue

                ## the other 2 keypoints to compare with i which is in detected indicies
                other_indicies = [idx for idx in detected_indicies if idx != i and idx not in invalid_keypoints ]

                if len(other_indicies) < 2:
                    continue
                j,k = other_indicies[0],other_indicies[1]

                ## measure The Distance Between Detected Keypoints i and j then i and k   'court keypoint from Main'
                d_ij = measure_distance(frame_keypoints[i],frame_keypoints[j])
                d_ik = measure_distance(frame_keypoints[i], frame_keypoints[k])

                ## measure The Distance Between tactical Keypoints i and j then i and k 'Tactical keypoint from __init__'
                t_ij = measure_distance(self.key_points[i],self.key_points[j])
                t_ik = measure_distance(self.key_points[i], self.key_points[k])

                if t_ij > 0 and t_ik > 0:
                    prop_detected = d_ij/d_ik if d_ik > 0 else float('inf')
                    prop_tactical = t_ij/t_ik if t_ik > 0 else float('inf')

                    error = (prop_detected - prop_tactical) / prop_tactical
                    error = abs(error)

                    ## هذا يمنع النقاط الغلط تخرب الـ Homography
                    if error > 0.8: # this is a miss detection
                        keypoints_list[frame_idx].xy[0][i] *= 0
                        keypoints_list[frame_idx].xyn[0][i] *= 0
                        invalid_keypoints.append(i)  # this mean i we compare it so make it invalide

        return keypoints_list

    ## using respective transformations
    """
    هذا قلب المشروع ❤️

يحّول مواقع اللاعبين من الفيديو → خريطة تكتيكية    

    source_points = نقاط الملعب في الصورة
    target_points = نقاط الملعب التكتيكي

       كيف الكودين يشتغلوا مع بعض 🔗
   1️⃣ TacticalViewConverter يجهّز البيانات

في كل فريم:   

ياخذ:   

   detected_keypoints ← من الفيديو
 
   self.key_points ← من الملعب التكتيكي

يختار فقط النقاط الصحيحة   
    
    """
    def transform_players_to_tactical_view(self,keypoints_list,player_tracks):
        tactical_player_positions = [] # positions of the tactical players that are converted by homography model

        for frame_idx,(frame_keypoints,frame_tracks) in enumerate(zip(keypoints_list,player_tracks)):
            tactical_positions = {} # Dict It will Have A multiple Players

            frame_keypoints = frame_keypoints.xy.tolist()[0]

            if frame_keypoints is None or len(frame_keypoints) == 0:
                tactical_player_positions.append(tactical_positions) ## add empty dict.
                continue

            detected_keypoints = frame_keypoints

            valid_indicies = [i for i ,kp in enumerate(detected_keypoints) if kp[0]>0 and kp[1]>0]

            ## we need 4 points at least to works
            if len(valid_indicies) < 4:
                tactical_player_positions.append(tactical_positions) # Also add empty dict.
                continue

            source_points = np.array([detected_keypoints[i] for i in valid_indicies],dtype=np.float32)
            target_points = np.array([self.key_points[i] for i in valid_indicies],dtype=np.float32)

            try:
                homography = Homography(source_points,target_points)
                for player_id,player_data in frame_tracks.items():
                    bbox = player_data['bbox']
                    player_position = np.array([get_foot_position(bbox)])
                    tactical_position = homography.transform_points(player_position) ## After Initalizeit on source and target points
                    tactical_positions[player_id] = tactical_position[0].tolist()

            except(ValueError,cv2.error) as e:
                pass

            tactical_player_positions.append(tactical_positions)
        return tactical_player_positions






