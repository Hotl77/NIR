from Configuration import *
import DatasetClasses
from TrainClass import TrainTestClass
from FresUNet import FresUNet
import os
def main():

    current_dir = os.path.dirname(os.path.abspath(__file__))

    project_root = os.path.dirname(current_dir)

    dataset_dir = os.path.join(project_root, 'dataset\\')
    results_dir = os.path.join(project_root, 'results\\')


    if DATA_AUG:
        data_transform = tr.Compose([DatasetClasses.RandomFlip(), DatasetClasses.RandomRot()])
    else:
        data_transform = None

    train_dataset = DatasetClasses.ChangeDetectionDataset(dataset_dir, train = True, stride = TRAIN_STRIDE, transform=data_transform)
    weights = torch.FloatTensor(train_dataset.weights).cuda()
    train_loader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True, num_workers = 4)

    test_dataset = DatasetClasses.ChangeDetectionDataset(dataset_dir, train = False, stride = TRAIN_STRIDE)
    test_loader = DataLoader(test_dataset, batch_size = BATCH_SIZE, shuffle = True, num_workers = 4)

    if TYPE == 0:
    #     net, net_name = Unet(2*3, 2), 'FC-EF'
    #     net, net_name = SiamUnet_conc(3, 2), 'FC-Siam-conc'
    #     net, net_name = SiamUnet_diff(3, 2), 'FC-Siam-diff'
          net, net_name = FresUNet(2*3, 2), 'FresUNet'
    elif TYPE == 1:
    #     net, net_name = Unet(2*4, 2), 'FC-EF'
    #     net, net_name = SiamUnet_conc(4, 2), 'FC-Siam-conc'
    #     net, net_name = SiamUnet_diff(4, 2), 'FC-Siam-diff'
          net, net_name = FresUNet(2*4, 2), 'FresUNet'
    elif TYPE == 2:
    #     net, net_name = Unet(2*10, 2), 'FC-EF'
    #     net, net_name = SiamUnet_conc(10, 2), 'FC-Siam-conc'
    #     net, net_name = SiamUnet_diff(10, 2), 'FC-Siam-diff'
          net, net_name = FresUNet(2*10, 2), 'FresUNet'
    elif TYPE == 3:
    #     net, net_name = Unet(2*13, 2), 'FC-EF'
    #     net, net_name = SiamUnet_conc(13, 2), 'FC-Siam-conc'
    #     net, net_name = SiamUnet_diff(13, 2), 'FC-Siam-diff'
          net, net_name = FresUNet(2*13, 2), 'FresUNet'


    net.cuda()

    criterion = nn.NLLLoss(weight=weights) # to be used with logsoftmax output

    TrainTestClass.train(results_dir, net, net_name,train_loader,train_dataset,test_dataset, criterion)
    
    



if __name__ == "__main__":
    main()
