from Configuration import *

class Load_Dataset(object):

    @staticmethod
    def adjust_shape(I, s):
        """Adjust shape of grayscale image I to s."""

        # crop if necesary
        I = I[:s[0],:s[1]]
        si = I.shape

        # pad if necessary
        p0 = max(0,s[0] - si[0])
        p1 = max(0,s[1] - si[1])

        return np.pad(I,((0,p0),(0,p1)),'edge')
    

    @staticmethod
    def read_sentinel_img(path):
        """Read cropped Sentinel-2 image: RGB bands."""
        im_name = os.listdir(path)[0][:-7]
        r = imageio.imread(path + im_name + "B04.tif")
        g = imageio.imread(path + im_name + "B03.tif")
        b = imageio.imread(path + im_name + "B02.tif")

        I = np.stack((r,g,b),axis=2).astype('float32')

        if NORMALISE_IMGS:
            I = (I - I.mean()) / I.std()

        return I
    
    @staticmethod
    def read_sentinel_img_4(path):
        """Read cropped Sentinel-2 image: RGB and NIR bands."""
        im_name = os.listdir(path)[0][:-7]
        r = imageio.imread(path + im_name + "B04.tif")
        g = imageio.imread(path + im_name + "B03.tif")
        b = imageio.imread(path + im_name + "B02.tif")
        nir = imageio.imread(path + im_name + "B08.tif")

        I = np.stack((r,g,b,nir),axis=2).astype('float32')

        if NORMALISE_IMGS:
            I = (I - I.mean()) / I.std()

        return I
    
    @staticmethod
    def read_sentinel_img_leq20(path):
        """Read cropped Sentinel-2 image: bands with resolution less than or equals to 20m."""
        im_name = os.listdir(path)[0][:-7]

        r = imageio.imread(path + im_name + "B04.tif")
        s = r.shape
        g = imageio.imread(path + im_name + "B03.tif")
        b = imageio.imread(path + im_name + "B02.tif")
        nir = imageio.imread(path + im_name + "B08.tif")

        ir1 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B05.tif"),2),s)
        ir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B06.tif"),2),s)
        ir3 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B07.tif"),2),s)
        nir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B8A.tif"),2),s)
        swir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B11.tif"),2),s)
        swir3 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B12.tif"),2),s)

        I = np.stack((r,g,b,nir,ir1,ir2,ir3,nir2,swir2,swir3),axis=2).astype('float32')

        if NORMALISE_IMGS:
            I = (I - I.mean()) / I.std()

        return I
    
    @staticmethod
    def read_sentinel_img_leq60(path):
        """Read cropped Sentinel-2 image: all bands."""
        im_name = os.listdir(path)[0][:-7]

        r = imageio.imread(path + im_name + "B04.tif")
        s = r.shape
        g = imageio.imread(path + im_name + "B03.tif")
        b = imageio.imread(path + im_name + "B02.tif")
        nir = imageio.imread(path + im_name + "B08.tif")

        ir1 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B05.tif"),2),s)
        ir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B06.tif"),2),s)
        ir3 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B07.tif"),2),s)
        nir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B8A.tif"),2),s)
        swir2 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B11.tif"),2),s)
        swir3 = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B12.tif"),2),s)

        uv = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B01.tif"),6),s)
        wv = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B09.tif"),6),s)
        swirc = Load_Dataset.adjust_shape(zoom(imageio.imread(path + im_name + "B10.tif"),6),s)

        I = np.stack((r,g,b,nir,ir1,ir2,ir3,nir2,swir2,swir3,uv,wv,swirc),axis=2).astype('float32')

        if NORMALISE_IMGS:
            I = (I - I.mean()) / I.std()

        return I
    
    @staticmethod
    def read_sentinel_img_trio(path):
        """Read cropped Sentinel-2 image pair and change map."""
    #     read images
        if TYPE == 0:
            I1 = Load_Dataset.read_sentinel_img(path + '/imgs_1/')
            I2 = Load_Dataset.read_sentinel_img(path + '/imgs_2/')
        elif TYPE == 1:
            I1 = Load_Dataset.read_sentinel_img_4(path + '/imgs_1/')
            I2 = Load_Dataset.read_sentinel_img_4(path + '/imgs_2/')
        elif TYPE == 2:
            I1 = Load_Dataset.read_sentinel_img_leq20(path + '/imgs_1/')
            I2 = Load_Dataset.read_sentinel_img_leq20(path + '/imgs_2/')
        elif TYPE == 3:
            I1 = Load_Dataset.read_sentinel_img_leq60(path + '/imgs_1/')
            I2 = Load_Dataset.read_sentinel_img_leq60(path + '/imgs_2/')

        cm = imageio.imread(path + '/cm/cm.png', mode='L') != 0

        # crop if necessary
        s1 = I1.shape
        s2 = I2.shape
        I2 = np.pad(I2,((0, s1[0] - s2[0]), (0, s1[1] - s2[1]), (0,0)),'edge')


        return I1, I2, cm
    
    @staticmethod
    def reshape_for_torch(I):
        """Transpose image for PyTorch coordinates."""
    #     out = np.swapaxes(I,1,2)
    #     out = np.swapaxes(out,0,1)
    #     out = out[np.newaxis,:]
        out = I.transpose((2, 0, 1))
        return torch.from_numpy(out)
    
    


class RandomFlip(object):
    """Flip randomly the images in a sample."""

#     def __init__(self):
#         return

    def __call__(self, sample):
        I1, I2, label = sample['I1'], sample['I2'], sample['label']

        if random.random() > 0.5:
            I1 =  I1.numpy()[:,:,::-1].copy()
            I1 = torch.from_numpy(I1)
            I2 =  I2.numpy()[:,:,::-1].copy()
            I2 = torch.from_numpy(I2)
            label =  label.numpy()[:,::-1].copy()
            label = torch.from_numpy(label)

        return {'I1': I1, 'I2': I2, 'label': label}



class RandomRot(object):
    """Rotate randomly the images in a sample."""

#     def __init__(self):
#         return

    def __call__(self, sample):
        I1, I2, label = sample['I1'], sample['I2'], sample['label']

        n = random.randint(0, 3)
        if n:
            I1 =  sample['I1'].numpy()
            I1 = np.rot90(I1, n, axes=(1, 2)).copy()
            I1 = torch.from_numpy(I1)
            I2 =  sample['I2'].numpy()
            I2 = np.rot90(I2, n, axes=(1, 2)).copy()
            I2 = torch.from_numpy(I2)
            label =  sample['label'].numpy()
            label = np.rot90(label, n, axes=(0, 1)).copy()
            label = torch.from_numpy(label)

        return {'I1': I1, 'I2': I2, 'label': label}

class ChangeDetectionDataset(Dataset):
    """Change Detection dataset class, used for both training and test data."""

    def __init__(self, path, train = True, patch_side = 96, stride = None, use_all_bands = False, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """

        # basics
        self.transform = transform
        self.path = path
        self.patch_side = patch_side
        if not stride:
            self.stride = 1
        else:
            self.stride = stride

        if train:
            fname = 'train.txt'
        else:
            fname = 'test.txt'

#         print(path + fname)
        self.names = read_csv(path + fname).columns
        self.n_imgs = self.names.shape[0]

        n_pix = 0
        true_pix = 0


        # load images
        self.imgs_1 = {}
        self.imgs_2 = {}
        self.change_maps = {}
        self.n_patches_per_image = {}
        self.n_patches = 0
        self.patch_coords = []
        for im_name in tqdm(self.names):
            # load and store each image
            I1, I2, cm = Load_Dataset.read_sentinel_img_trio(path + im_name)
            self.imgs_1[im_name] = Load_Dataset.reshape_for_torch(I1)
            self.imgs_2[im_name] = Load_Dataset.reshape_for_torch(I2)
            self.change_maps[im_name] = cm

            s = cm.shape
            n_pix += np.prod(s)
            true_pix += cm.sum()

            # calculate the number of patches
            s = self.imgs_1[im_name].shape
            n1 = ceil((s[1] - self.patch_side + 1) / self.stride)
            n2 = ceil((s[2] - self.patch_side + 1) / self.stride)
            n_patches_i = n1 * n2
            self.n_patches_per_image[im_name] = n_patches_i
            self.n_patches += n_patches_i

            # generate path coordinates
            for i in range(n1):
                for j in range(n2):
                    # coordinates in (x1, x2, y1, y2)
                    current_patch_coords = (im_name,
                                    [self.stride*i, self.stride*i + self.patch_side, self.stride*j, self.stride*j + self.patch_side],
                                    [self.stride*(i + 1), self.stride*(j + 1)])
                    self.patch_coords.append(current_patch_coords)

        self.weights = [ FP_MODIFIER * 2 * true_pix / n_pix, 2 * (n_pix - true_pix) / n_pix]

        



    def get_img(self, im_name):
        return self.imgs_1[im_name], self.imgs_2[im_name], self.change_maps[im_name]

    def __len__(self):
        return self.n_patches

    def __getitem__(self, idx):
        current_patch_coords = self.patch_coords[idx]
        im_name = current_patch_coords[0]
        limits = current_patch_coords[1]
        centre = current_patch_coords[2]

        I1 = self.imgs_1[im_name][:, limits[0]:limits[1], limits[2]:limits[3]]
        I2 = self.imgs_2[im_name][:, limits[0]:limits[1], limits[2]:limits[3]]

        label = self.change_maps[im_name][limits[0]:limits[1], limits[2]:limits[3]]
        label = torch.from_numpy(1*np.array(label)).float()

        sample = {'I1': I1, 'I2': I2, 'label': label}

        if self.transform:
            sample = self.transform(sample)

        return sample
    