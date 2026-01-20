import os
import glob
import json
import torch
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from functools import partial
import torch.nn.functional as F
import nibabel as nib
import tqdm

def cast_num_frames(t, *, frames):
    f = t.shape[1]
    if f%frames==0:
        return t[:,:-(frames-1)]
    if f%frames==1:
        return t
    else:
        return t[:,:-((f%frames)-1)]


class CTReportDataset(Dataset):
    def __init__(self, args, data_folder, xlsx_file, tokenizer, min_slices=20, resize_dim=480, num_frames=10, force_num_frames=True):
        self.data_folder = data_folder
        self.min_slices = min_slices
        self.tokenizer = tokenizer
        self.max_seq_length = args.max_seq_length
        self.num_frames = num_frames
        # self.temporal_patch_size = args.temporal_patch_size
        self.temporal_patch_size = getattr(args, "temporal_patch_size", 2)

        self.accession_to_text = self.load_accession_text(xlsx_file)
        self.paths=[]
        self.samples = self.prepare_samples()

        self.transform = transforms.Compose([
            transforms.Resize((resize_dim,resize_dim)),
            transforms.ToTensor()
        ])
        self.nii_to_tensor = partial(self.nii_img_to_tensor, transform = self.transform)
        self.cast_num_frames_fn = partial(cast_num_frames, frames = num_frames) if force_num_frames else identity

    def load_accession_text(self, xlsx_file):
        # df = pd.read_excel(xlsx_file)
        df = pd.read_csv(xlsx_file)
        
        df["VolumeName"] = (df["VolumeName"]
                    .astype(str)
                    .str.replace(".nii.gz", "", regex=False)
                    .str.replace(".npz", "", regex=False)
                    .str.replace("_a_1", "", regex=False)
                    .str.replace("_a_2", "", regex=False)
                    .str.strip())
        df = df.drop_duplicates(subset = ['VolumeName'])
        
        df = df.dropna(subset = ['Findings_EN'])
        
        accession_to_text = {}
        for index, row in df.iterrows():
            accession_to_text[row['VolumeName']] = row["Findings_EN"]
        return accession_to_text
    
        
    def jpg_folder_to_tensor(self, folder):
        jpgs = sorted(glob.glob(os.path.join(folder, "*.jpg")))
        if len(jpgs) == 0:
            return None

        # choose fixed temporal length
        K = self.num_frames * self.temporal_patch_size
        if len(jpgs) < K:
            return None

        idx = np.linspace(0, len(jpgs) - 1, K).astype(int)

        frames = []
        for i in idx:
            img = Image.open(jpgs[i]).convert("L")
            t = self.transform(img)
            frames.append(t)

        video = torch.stack(frames)
        # video = video.unsqueeze(0)
        video = video.permute(1, 0, 2, 3)
        return video


#     def prepare_samples(self):
#         samples = []
#         for patient_folder in tqdm.tqdm(glob.glob(os.path.join(self.data_folder, '*'))):
#             for accession_folder in glob.glob(os.path.join(patient_folder, '*')):
#                 accession_number = os.path.basename(accession_folder)
#                 if accession_number not in self.accession_to_text:
#                     continue

#                 impression_text = self.accession_to_text[accession_number]

#                 for nii_file in glob.glob(os.path.join(accession_folder, '*.npz')):
#                     # Construct the input text with the included metadata
#                     if impression_text == "Not given.":
#                         impression_text=""

#                     input_text_concat = str(impression_text)

#                     input_text = f'{input_text_concat}'
#                     samples.append((nii_file, input_text_concat))
#                     self.paths.append(nii_file)

#         return samples
    def prepare_samples(self):

        print("NUM REPORT KEYS:", len(self.accession_to_text))
        samples = []

        for accession_folder in tqdm.tqdm(
            glob.glob(os.path.join(self.data_folder, '*'))
        ):
            accession_number = os.path.basename(accession_folder)

            if accession_number not in self.accession_to_text:
                continue

            jpgs = sorted(glob.glob(os.path.join(accession_folder, '*.jpg')))
            if len(jpgs) == 0:
                continue

            impression_text = self.accession_to_text[accession_number]
            impression_text = "" if impression_text == "Not given." else str(impression_text)

            samples.append((accession_folder, impression_text))
            self.paths.append(accession_folder)

        print("TOTAL SAMPLES COLLECTED:", len(samples))
        return samples


    def __len__(self):
        return len(self.samples)

    def nii_img_to_tensor(self, path, transform):
        img_data = np.load(path)["arr_0"]
    
        img_data= np.transpose(img_data, (1, 2, 0))
        img_data = img_data*1000
        hu_min, hu_max = -1000, 200
        img_data = np.clip(img_data, hu_min, hu_max)

        img_data = (((img_data+400 ) / 600)).astype(np.float32)
        slices=[]

        tensor = torch.tensor(img_data)

        # Get the dimensions of the input tensor
        target_shape = (480,480,240)
        
        # Extract dimensions
        h, w, d = tensor.shape

        # Calculate cropping/padding values for height, width, and depth
        dh, dw, dd = target_shape
        h_start = max((h - dh) // 2, 0)
        h_end = min(h_start + dh, h)
        w_start = max((w - dw) // 2, 0)
        w_end = min(w_start + dw, w)
        d_start = max((d - dd) // 2, 0)
        d_end = min(d_start + dd, d)

        # Crop or pad the tensor
        tensor = tensor[h_start:h_end, w_start:w_end, d_start:d_end]

        pad_h_before = (dh - tensor.size(0)) // 2
        pad_h_after = dh - tensor.size(0) - pad_h_before

        pad_w_before = (dw - tensor.size(1)) // 2
        pad_w_after = dw - tensor.size(1) - pad_w_before

        pad_d_before = (dd - tensor.size(2)) // 2
        pad_d_after = dd - tensor.size(2) - pad_d_before

        tensor = torch.nn.functional.pad(tensor, (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after), value=-1)

        tensor = tensor.permute(2, 0, 1)
        
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        return tensor[0]

    
    def __getitem__(self, index):
        img, text = self.samples[index]
        img_id = img.split("/")[-1]
        # tensor = self.nii_to_tensor(img)
        tensor = self.jpg_folder_to_tensor(img)
        ids = self.tokenizer(text)[:self.max_seq_length]
        mask = [1] * len(ids)
        seq_lenght = len(ids)
        sample = (img_id, tensor, ids, mask, seq_lenght)
        return sample
