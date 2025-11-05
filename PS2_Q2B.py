import numpy as np
import os
import sys
import scipy.io.wavfile as wav

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'python_speech_features-master'))
sys.path.insert(0, repo_root)
from python_speech_features import mfcc

# paths
mystery1_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/mystery1.txt"))
mystery2_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/mystery2.txt"))

no_template_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/no_template.txt"))
no_template_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/no_template.wav"))
no_validation_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/no_validation.txt"))
no_validation_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/no_validation.wav"))

yes_template_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/yes_template.txt"))
yes_template_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/yes_template.wav"))
yes_validation_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/yes_validation.txt"))
yes_validation_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/yes_validation.wav"))

recorded_no_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/recorded_no.wav"))
recorded_yes_wav_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "DTWdata/recorded_yes.wav"))

def load_mfcc(path):
    mfcc = np.loadtxt(path)
    # print(f"{path} has shape {mfcc.shape} \n")
    return mfcc

# Euclidean distance
def distance(sequence1, sequence2):
    # print(f"sequence1: {sequence1} \n")
    # print(f"sequence2: {sequence2} \n")
    difference = sequence1 - sequence2
    # print(f"difference: {difference} \n")
    dist = np.dot(difference, difference)
    # print(f"dist (squared): {dist} \n") 
    dist = np.sqrt(dist)
    return dist

def dtw(sequence1, sequence2):
    # dimensions
    num_rows = sequence1.shape[0]
    num_cols = sequence2.shape[0]

    # initialize DTW matrix with infinities
    dtw_matrix = np.zeros((num_rows + 1, num_cols + 1)) 
    dtw_matrix[0, 1:] = np.inf
    dtw_matrix[1:, 0] = np.inf

    # base case
    dtw_matrix[0, 0] = 0

    # fill in the DTW matrix
    for i in range(1, num_rows + 1):
        for j in range(1, num_cols + 1):
            dist = distance(sequence1[i - 1], sequence2[j - 1])
            dtw_min = min(dtw_matrix[i - 1, j], dtw_matrix[i, j - 1],dtw_matrix[i - 1, j - 1]) # min of up, left, diagonal
            dtw_matrix[i, j] = dist + dtw_min
    
    return dtw_matrix[num_rows, num_cols]

no_template_vs_no_validation = dtw(load_mfcc(no_template_path), load_mfcc(no_validation_path))
no_template_vs_yes_validation = dtw(load_mfcc(no_template_path), load_mfcc(yes_validation_path))
print(f"DTW distance between no_template and no_validation: {no_template_vs_no_validation}")
print(f"DTW distance between no_template and yes_validation: {no_template_vs_yes_validation}")

m1 = load_mfcc(mystery1_path)
m2 = load_mfcc(mystery2_path)
yes_template = load_mfcc(yes_template_path)
no_template  = load_mfcc(no_template_path)

m1_yes = dtw(m1, yes_template)
m1_no  = dtw(m1, no_template)
m2_yes = dtw(m2, yes_template)
m2_no  = dtw(m2, no_template)

print(f"Distances for mystery1: yes={m1_yes}, no={m1_no}")
print(f"Distances for mystery2: yes={m2_yes}, no={m2_no}")

(rate,sig) = wav.read(recorded_no_wav_path)
recorded_no_mfcc = mfcc(sig,rate)
# print(recorded_no_mfcc)

(rate,sig) = wav.read(recorded_yes_wav_path)
recorded_yes_mfcc = mfcc(sig,rate)
# print(recorded_yes_mfcc)

recorded_no_mfcc_vs_yes = dtw(recorded_no_mfcc, yes_template)
recorded_no_mfcc_vs_no = dtw(recorded_no_mfcc, no_template)
recorded_yes_mfcc_vs_yes = dtw(recorded_yes_mfcc, yes_template)
recorded_yes_mfcc_vs_no  = dtw(recorded_yes_mfcc, no_template)
print(f"Distances for recorded_no.wav: yes={recorded_no_mfcc_vs_yes}, no={recorded_no_mfcc_vs_no}")
print(f"Distances for recorded_yes.wav: yes={recorded_yes_mfcc_vs_yes}, no={recorded_yes_mfcc_vs_no}")

