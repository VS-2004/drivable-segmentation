from phase1.step1_setup import setup_nuscenes
from phase1.step2_mask_generation import generate_masks
from phase1.step3_preprocess import preprocess_data
from phase1.step4_dataset import create_dataset
from phase1.step5_augmentations import get_transforms
from phase1.step6_dataloader import create_dataloader

def main():
    setup_nuscenes()
    generate_masks()
    preprocess_data()
    create_dataset()
    get_transforms()
    create_dataloader()

if __name__ == "__main__":
    main()