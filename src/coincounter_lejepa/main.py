import lejepa
import roboflow
import dotenv
import os

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

from coincounter_lejepa.crop_coins import crop_from_coco
from coincounter_lejepa.train_lejepa import train_lejepa

def download_dataset(api_key: str):
    rf: roboflow.Roboflow = roboflow.Roboflow(api_key=api_key)
    project = rf.workspace("jaroslavs-workspace-4cvs7").project("coins-lygy8")

    # Změňte číslo verze, pokud máte jinou než 1
    version = project.version(33)

    # Formát "coco" stáhne obrázky i anotace/masky v JSONu
    dataset = version.download(model_format="coco", location="./coins-data")
    print("Staženo do:", dataset.location)


def main():
    # Jednorozměrný statistický test (Epps-Pulley)
    univariate_test = lejepa.univariate.EppsPulley(n_points=17)

    # Vícerozměrný test pomocí náhodných projekcí (slices)
    sigreg_loss_fn = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=univariate_test,
        num_slices=1024
    )

if __name__ == "__main__":
    dotenv.load_dotenv()
    api_key = os.getenv("ROBOFLOW_API_KEY")
    assert api_key is not None, "ROBOFLOW_API_KEY is not set"
    train_lejepa()
