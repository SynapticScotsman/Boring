
from pathlib import Path

import ast
import yaml

try:
    from yaml import CLoader as Loader
except ImportError as e:
    from yaml import Loader


          
class Config():
    def __init__(self,config_filename:str="ipconfig.yaml"):

        path = Path(__file__).resolve()
        # use with the auto open and close
        with open(path.parent / config_filename, "r") as file:
            # read and sets the robot addr and base ID
            self.set_config(yaml.load(file, Loader))
            
    # grSim's own out-of-the-box Vision Multicast port, used only if the config
    # file predates the grsim-port key.
    GRSIM_DEFAULT_VISION_PORT = 10020

    def set_config(self,raw):
        self.blue = raw["blue"]
        self.yellow = raw["yellow"]
        self.grSim_addr = (raw["grSim"]["ip"], raw["grSim"]["port"])
        self.game_controller = raw["gc"]["multicast-group"], raw["gc"]["port"]

        self.use_grSim_vision = raw["use_grSim_vision"]
        self.us_yellow = raw["us_yellow"]
        self.us_positive = raw["us_positive"]
        self.send_to_grSim = raw["send_to_grSim"]

        # Vision is read last because the port we listen on depends on
        # use_grSim_vision. grSim and real SSL-Vision can sit on different
        # ports, and listening on the wrong one fails silently - the socket
        # binds fine and simply never receives anything.
        self.vision_group = raw["vision"]["multicast-group"]
        self.ssl_vision_port = raw["vision"]["port"]
        self.grsim_vision_port = raw["vision"].get(
            "grsim-port", self.GRSIM_DEFAULT_VISION_PORT
        )
        self.vision = (self.vision_group, self.vision_port)

    @property
    def vision_port(self) -> int:
        """Port to actually listen on, given the current vision source."""
        return self.grsim_vision_port if self.use_grSim_vision else self.ssl_vision_port

    @property
    def vision_source(self) -> str:
        """Human-readable name of the current vision source, for logs."""
        return "grSim" if self.use_grSim_vision else "SSL-Vision"
   
    

if __name__ == "__main__":
    server_config = Config()
    print(server_config.blue)