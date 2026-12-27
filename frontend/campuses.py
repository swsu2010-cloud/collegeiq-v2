"""Local presentation assets for the five pilot universities."""
from pathlib import Path
from services.collegeiq import CAMPUSES

ASSETS = Path(__file__).resolve().parent / "assets" / "colleges"
STATES = {"stanford": "California", "berkeley": "California", "ucla": "California",
          "purdue": "Indiana", "asu": "Arizona"}
PHOTOS = {
    "stanford": ("Stanford_Oval_May_2011_panorama.jpg", "King of Hearts", "by-sa/3.0"),
    "berkeley": ("Berkeley_glade_afternoon.jpg", "Gku", "by-sa/3.0"),
    "ucla": ("Royce_Hall_post_rain.jpg", "Alton", "by-sa/3.0"),
    "purdue": ("Engineering_Fountain_Purdue_University_2016_03.jpg", "Julian Herzog", "by/4.0"),
    "asu": ("2021_Arizona_State_University%2C_Tempe_Campus%2C_Old_Main.jpg", "Beyond My Ken", "by-sa/4.0"),
}


def asset(name, extension="png"):
    return str(ASSETS / f"{CAMPUSES[name][0]}.{extension}")


def credit(name):
    file, author, license = PHOTOS[CAMPUSES[name][0]]
    return (f"[Photo by {author}](https://commons.wikimedia.org/wiki/File:{file}) · "
            f"[CC {license.replace('/', ' ').upper()}](https://creativecommons.org/licenses/{license}/)")
