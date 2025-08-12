# %% Parameters & Pathes
COVID_PATH = '/kaggle/input/covidimages/COVID'
NON_COVID_PATH = '/kaggle/input/covidimages/non-COVID'
IMG_SIZE = (224, 224)

# %% Data Loading


def load_images(covid_path, non_covid_path, img_size):
    def load_folder(path, label):
        imgs, lbls = [], []
        for filename in os.listdir(path):
            if filename.lower().endswith('.png'):
                try:
                    img = load_img(os.path.join(path, filename),
                                   target_size=img_size, color_mode='grayscale')
                    imgs.append(img_to_array(img))
                    lbls.append(label)
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        return imgs, lbls

    covid_imgs, covid_labels = load_folder(covid_path, 1)
    non_covid_imgs, non_covid_labels = load_folder(non_covid_path, 0)

    images = covid_imgs + non_covid_imgs
    labels = covid_labels + non_covid_labels

    return np.array(images), np.array(labels)


# %% load
X, y = load_images(COVID_PATH, NON_COVID_PATH, IMG_SIZE)
print(f"Total images loaded: {len(X)}\nImage shape: {X[0].shape}")
print(f"COVID cases: {np.sum(y)}\nNon-COVID cases: {len(y) - np.sum(y)}")
