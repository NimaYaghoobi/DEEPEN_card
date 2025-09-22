import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import pickle as io

# Custom Dataset class
class CustomDataset(Dataset):
    def __init__(self, data_dir, cases):
        """Initialization
        Args:
            data_dir (str): Path to the dataset directory containing images.
            transform (callable, optional): A function/transform to apply to the images.
        """
        self.data_dir = data_dir

        lst = os.listdir(data_dir)
        sublist = []
        for index in cases:
            fname = os.listdir(data_dir+lst[index])[0]
            sublist.append(data_dir+lst[index]+'/'+fname)
        self.image_paths = sublist

    def __len__(self):
        """Returns the size of the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Generates one sample of data."""
        kspaceList = list([])
        coilList = list([])
        maskList = list([])
        
        picklefile = self.image_paths[idx]
        
        if os.path.isfile(picklefile):
            # print("Reading training dataset from:",picklefile)
            with open(picklefile, 'rb') as file:
                vImgData,vCoilSensitivities,mask,_ = io.load(file)

                for i in range(vImgData.shape[3]):
                    kspaceList.append(vImgData[:,:,:,i,:])
                    coilList.append(vCoilSensitivities[:,:,:,0,i])
                    maskList.append(mask[:,:,:,i,:])

        return kspaceList, coilList, maskList
    
    
import torch
from torch.utils.data import Dataset, DataLoader
import os
import pickle as io

class CustomDataset_new(Dataset):
    def __init__(self, data_dir, cases, slice_index=None):  # optional slice selection
        self.data_dir = data_dir
        self.slice_index = slice_index  # store the slice index

        lst = os.listdir(data_dir)
        sublist = []
        for index in cases:
            fname = os.listdir(os.path.join(data_dir, lst[index]))[0]
            sublist.append(os.path.join(data_dir, lst[index], fname))
        self.image_paths = sublist

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        kspaceList = list([])
        coilList = list([])
        maskList = list([])

        picklefile = self.image_paths[idx]

        if os.path.isfile(picklefile):
            with open(picklefile, 'rb') as file:
                vImgData, vCoilSensitivities, _, mask = io.load(file)

                for i in range(vImgData.shape[3]):
                    if self.slice_index is not None and i != self.slice_index:
                        continue  # skip all except the selected slice

                    kspaceList.append(vImgData[:, :, :, i, 3])
                    coilList.append(vCoilSensitivities[:, :, :, 0, i])
                    maskList.append(mask[:, :, :, i, 3])

                    if self.slice_index is not None:
                        break  # stop after one slice

        return kspaceList, coilList, maskList
