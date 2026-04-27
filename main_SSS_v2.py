# =============================================================================
# agambino: 
# Updated to 1.3.4

# =============================================================================
# FUNCTIONS

import os
import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree #equivalent to knnsearch in matlab
import networkx as nx #to connect the links



class traj_SSS:
    def __init__(self, traj_list, polyorder, Text, min_traj_length, dmin):
        self.polyorder = polyorder
        self.Text = Text
        self.min_traj_length = min_traj_length
        self.dmin = dmin

        self.traj_list = traj_list
        self.traj_dic = None #dictionary

        #1) create extensions from traj_dic
        self.exts_traj_dic = None  # Store extensions
        self.short_traj_dic = None   # Store short or non-extended trajs

        self.traj_smoothed = None

    def traj_list_to_dictionary(self):
        traj_dic = defaultdict(list)
        for tr in self.traj_list:
            #if tr[0] == -1: #for now, gets rid of -1 points
                #continue
            #print(np.array(tr[1:]).shape)
            traj_dic[tr[0]].append(tr[:])
        self.traj_dic = traj_dic
        #print(traj_dic[2469])
        return traj_dic

    def create_extensions(self):
        """
        Create polynomial extensions for trajectories with length >= Lmin.
        Stores in self.data_extended, missing short trajectories in self.data_not.
        """
        data_ext = {}
        data_not = []
        Lmin = self.min_traj_length
        Text = self.Text

        for traj_id, traj_data in self.traj_dic.items():
            traj_array = np.array(traj_data)
            if len(traj_array) >= Lmin:
                x, y, z, t = traj_array[:, 1], traj_array[:, 2], traj_array[:, 3], traj_array[:, -1]
                x_ext, t_ext = self.stiff_fit_trajs_extensions(x, y, z, t, len(traj_array)//2) #len(traj_array)//2 #Text//2
                nan_padding = np.full((x_ext.shape[0], 4), np.nan)
                extended_traj = np.column_stack(
                    (x_ext, nan_padding, t_ext))
                data_ext[traj_id] = extended_traj
            else:
                data_not.extend(traj_data)

        self.exts_traj_dic = data_ext
        self.short_traj_dic = data_not

    def stiff_fit_trajs_extensions(self, x, y, z, t, Lext):
        """
        Fit a second order polynomial to trajectory data and take only the Lext extensions.
        """
        coeffs_x = np.polyfit(t, x, 2)
        coeffs_y = np.polyfit(t, y, 2)
        coeffs_z = np.polyfit(t, z, 2)

        #t_ext = np.arange(t[0] - Lext, t[-1] + Lext + 1)
        t_before = np.arange(t[0] - Lext, t[0])
        t_after = np.arange(t[-1] + 1, t[-1] + Lext + 1)
        t_ext = np.concatenate((t_before, t_after))
        x_ext = np.polyval(coeffs_x, t_ext)
        y_ext = np.polyval(coeffs_y, t_ext)
        z_ext = np.polyval(coeffs_z, t_ext)

        return np.column_stack((x_ext, y_ext, z_ext)), t_ext

    def find_and_link_overlaps(self, dmin):
        """
        Detect overlaps at matching timestamps solely.
        Creates links only if points are at the same time and within dmin.
        Only links extension trajectories to original ones.
        """

        # Create a time dictionary of all points in trajectories.
        time_points_dict = defaultdict(list)
        for traj_points in self.traj_dic.values():
            for point in traj_points:
                time_points_dict[point[-1]].append(point) 

        # Get all points (ext + original)
        all_points = self.traj_list
        coords_all = np.array([p[1:4] for p in all_points])
        traj_ids_all = np.array([p[0] for p in all_points])
        #print(traj_ids_all)

        # Store original IDs for filtering
        self.traj_list_ids = set(traj_ids_all)

        # Build spatial index of *all points* for neighbor search
        tree = cKDTree(coords_all)

        links_dict = defaultdict(list)  # key: ext_traj_id, value: list of neighbor traj ids

        total_ext = len(self.exts_traj_dic)
        print(f"Processing {total_ext} extensions for matching time overlaps...")


        for ext_traj_id, ext_points in self.exts_traj_dic.items():
            ext_points_coords = ext_points[:, 0:3]
            ext_times = ext_points[:, -1]

            for i, t in enumerate(ext_times):
                # Get points at same timestamp
                points_at_time = time_points_dict.get(t, [])
                if not points_at_time:
                    #print('AAA')
                    continue
                #print(':)')

                coords_time = np.array([p[1:4] for p in points_at_time])
                #print(coords_time)
                # Build a KDTree for points at this timestamp
                tree_time = cKDTree(coords_time)

                # Search for neighbors within dmin
                #print(ext_points_coords[i])
                neighbor_idxs = tree_time.query_ball_point(ext_points_coords[i], r=dmin)
                for ni in neighbor_idxs:
                    #print(ni)
                    neighbor_point = points_at_time[ni]
                    neighbor_traj_id = neighbor_point[0]

                    # Skip self or same trajectory
                    if neighbor_traj_id == ext_traj_id:
                        continue

                    # Only link if neighbor is a *original* trajectory
                    if neighbor_traj_id in self.traj_list_ids:
                        #print(f"At time {t}, extension {ext_traj_id} overlaps with traj {neighbor_traj_id}")
                        # Record the link
                        links_dict[ext_traj_id].append(neighbor_traj_id)

        #total_links = sum(len(neighbors) for neighbors in links_dict.values())
        #print(f"Total links: {links_dict}")
        return links_dict


    def merge_linked_trajectories(self, links, min_occurrences=3):
        # Build graph
        G = nx.Graph()
        # Add nodes: all trajectory IDs
        traj_ids = set(self.traj_list[:,0])
        G.add_nodes_from(traj_ids)

        # Add edges: between linked trajectories
        for ext_id, neighbors in links.items():
            for neighbor in neighbors:
                # Only add if neighbor in trajectory IDs
                if neighbor in traj_ids:
                    G.add_edge(ext_id, neighbor)

        # Find connected components
        for component in nx.connected_components(G):
            component = list(component)
            # Merge all points belonging to trajectories in this component
            mask = np.isin(self.traj_list[:,0], component)
            merged_points = self.traj_list[mask]
            # Sort merged points by timestamp (assumed in last column)
            merged_points = merged_points[np.lexsort((merged_points[:, -1], merged_points[:, 0]))]
            # Assign a new ID, e.g., smallest ID in the component
            new_id = min(component)
            self.traj_list[mask, 0] = new_id

        total_links = sum(len(neighbors) for neighbors in links.values())
        print(f"Number of links: {total_links}")
        return self.traj_list

    def smooth_trajectories(self,min_traj_length):

        results = []
        trajs = defaultdict(list)

        for point in self.traj_list:
            traj_id = int(point[0])
            trajs[traj_id].append(point)

        for traj_id, points in trajs.items():
            points = np.array(points)
            t = np.array(points[:, -1])  # time/frame
            
            # Skip short trajectories
            if len(t) < min_traj_length:
                continue
            pos = points[:, 1:4]         # x,y,z

            # Fit polynomials for each coordinate
            #print(traj_id)
            coeffs_x = np.polyfit(t, pos[:, 0], self.polyorder)
            coeffs_y = np.polyfit(t, pos[:, 1], self.polyorder)
            coeffs_z = np.polyfit(t, pos[:, 2], self.polyorder)

            # Derivatives of polynomials
            Cx1 = np.polyder(coeffs_x)
            Cy1 = np.polyder(coeffs_y)
            Cz1 = np.polyder(coeffs_z)

            Cx2 = np.polyder(Cx1)
            Cy2 = np.polyder(Cy1)
            Cz2 = np.polyder(Cz1)

            # Fill all frames from min to max frame
            t_fill = np.arange(np.min(t), np.max(t) + 1)


            # Evaluate position, velocity, acceleration at each frame
            for frame in t_fill: #t_fill , t

                pos_eval = np.polyval(coeffs_x, frame), np.polyval(coeffs_y, frame), np.polyval(coeffs_z, frame)
                vel_eval = np.polyval(Cx1, frame), np.polyval(Cy1, frame), np.polyval(Cz1, frame)
                acc_eval = np.polyval(Cx2, frame), np.polyval(Cy2, frame), np.polyval(Cz2, frame)

                results.append([
                    int(traj_id),                 # index
                    *pos_eval,               # position
                    *vel_eval,               # velocity
                    *acc_eval,               # acceleration
                    int(frame)               # frame (or timestamp)
                ])
        self.traj_smoothed = results
        return results




#print out extensions to check everything is ok
def dictionary_to_traj_list(data_ext):
    traj_points = []
    for traj_id, traj_array in data_ext.items():
        for point in traj_array:
            traj_points.append([int(traj_id)] + list(point))
    return traj_points

# =============================================================================
# MAIN
        
polyorder = 2
Text = 70 #maximum allowed frames for extension [frames], 15
min_traj_length = 15 #minimum trajectory length to be fitted [frames] 
dmin = 0.2 #minimum distance for overlapping [mm]
#include velocity difference in stitching
repetitions = 5 #repetitions for the stitching algorythm
min_occurrences = 5

#save_name = 'SSS_collision_S'
save_name = 'SSS_test91_S' #_short
save_path = os.path.join(r'./', save_name)

# Load paths
trajectory_path = r'./'
#trajectory_file = f'trajectories_collision_S'
trajectory_file = f'trajectories_test91_S' #_short
traj3D_path = os.path.join(trajectory_path, trajectory_file)

# Load and initialize traj_list
traj_list = np.loadtxt(trajectory_file)
traj_list = traj_list[traj_list[:, 0] != -1] #for now get rid of all the -1
trsss = traj_SSS(traj_list, polyorder, Text, min_traj_length, dmin)

# Stitching
rep = 0
for i in range(repetitions):
    print(f"Repetition {i+1}/{repetitions}")
    trsss.traj_list_to_dictionary() #create trajectory dictionary
    trsss.create_extensions() # (1) create extensions
    links = trsss.find_and_link_overlaps(dmin) # (2) create links
    #links = filter_links_by_occurrence(links, min_occurrences) #minimum link occurences
    trsss.traj_list = trsss.merge_linked_trajectories(links, min_occurrences) # (3) merge links and update trajectory dictionary 

#save extensions
exts_traj_list = dictionary_to_traj_list(trsss.exts_traj_dic);
np.savetxt(os.path.join(r'./', 'extensions'), exts_traj_list, fmt=['%d', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%d'], delimiter='\t') #save results

#Smoothing
trsss.smooth_trajectories(min_traj_length)

#Save results
np.savetxt(save_path, trsss.traj_smoothed, fmt=['%d', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%.4f', '%d'], delimiter='\t') #save results
print('\n', 'Data saved.')