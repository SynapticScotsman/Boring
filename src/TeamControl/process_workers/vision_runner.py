from TeamControl.SSL.vision.frame import Frame
from TeamControl.SSL.vision.field import GeometryData
from TeamControl.network.ssl_sockets import Vision,VisionTracker
from TeamControl.utils.Logger import LogSaver

from TeamControl.process_workers.worker import BaseWorker

import numpy as np
import time



class VisionProcess(BaseWorker):
    GRSIM_CAMERAS = 4
    REAL_LIFE_CAMERAS = 1
    # seconds between "nothing is arriving" warnings
    SILENCE_WARN_INTERVAL = 5.0
    
    def __init__(self,is_running,logger):
        super().__init__(is_running=is_running,logger=logger)
        self.loop_timer = time.time()
        self.field = None
        self.frame = None
        self.frame_number = -1
        self.error_loop_count =0 
        
    @property
    def cameras(self):
        return self.GRSIM_CAMERAS if self.use_grSim is True else self.REAL_LIFE_CAMERAS
    
    @property
    def has_field(self):
        return self.field is not None

    @property
    def source(self):
        return "grSim" if self.use_grSim is True else "SSL-Vision"
    
    def setup(self,*args):
        output_q, use_grSim, vision_port = args
        self.use_grSim = use_grSim
        self.vision_port = vision_port
        self.output_q = output_q
        self.recv = Vision(is_running=self.is_running,port=vision_port)
        self.silent_since = time.time()
        self.last_silence_warning = 0.0
        self.logger.info(
            f"[VP] : listening for {self.source} on port {vision_port}, "
            f"expecting {self.cameras} camera(s)"
        )


    def step(self) -> bool:
        # listen for data
        new_vision_data = self.recv.listen()
        # if after timeout it is none
        if new_vision_data is None:
            self.warn_if_silent()
            # we don't have data, so return false
            return

        self.silent_since = None
                
        # if we received the vision data and it has type Detection: 
        if new_vision_data.HasField("detection"):
            self.update_detection(new_vision_data.detection)
                
        if new_vision_data.HasField("geometry"):
            self.update_geometry(new_vision_data.geometry)
            
        self.loop_timer = time.time()
    
    def warn_if_silent(self):
        """
        Warn about a silent vision socket, once every SILENCE_WARN_INTERVAL.

        The socket binds happily whether or not anything is publishing, so a
        port mismatch produces no error at all - just nothing. Name the port
        and the expected source so the mismatch is obvious from the log.
        """
        now = time.time()
        if self.silent_since is None:
            self.silent_since = now
        if now - self.last_silence_warning < self.SILENCE_WARN_INTERVAL:
            return
        self.last_silence_warning = now

        self.logger.warning(
            f"[VP] : no {self.source} data on port {self.vision_port} "
            f"for {now - self.silent_since:.0f}s"
        )
        if self.use_grSim is True:
            self.logger.warning(
                f"[VP] : check grSim is running and its Vision Multicast port "
                f"is {self.vision_port} (grSim defaults to 10020). "
                f"Set vision.grsim-port in ipconfig.yaml to match."
            )
        else:
            self.logger.warning(
                f"[VP] : check SSL-Vision is running and publishing to "
                f"224.5.23.2:{self.vision_port} on this network."
            )

    def update_geometry(self,new_geometry):
        # replace variable for simplicity
        self.field = GeometryData.from_proto(new_geometry)
        self.logger.debug(f"[VP] : frame: {self.frame_number} has geometry")
        self.send(self.field)
    
    def update_detection(self,new_detection_data):
        # if this frame number is older than the new frame
        if self.frame_number < new_detection_data.frame_number:
            # generates new frame
            self.frame_number = new_detection_data.frame_number
            self.frame = Frame.from_proto(new_detection_data,self.cameras)
            self.logger.debug(f"[VP] :We get new frame : {new_detection_data.frame_number}")
        
        
        # if same frame number = it is old frame
        elif self.frame_number == new_detection_data.frame_number:
            # we update the original frame
            self.logger.debug(f"[VP] : Updating old frame : {new_detection_data.frame_number}")
            self.frame.update(new_detection_data)
        # if the frame is now completed 
        self.logger.debug(f"hi me here {self.frame.is_completed is True}")

        if self.frame.is_completed is True:
            self.logger.debug(f"[VP] : frame: {self.frame_number} has been completed with {self.cameras} cameras , time taken = {time.time() - self.loop_timer}")
            self.send(self.frame)
            self.frame = None
            self.loop_timer = time.time()
    
    def send(self,data):
        self.logger.debug("Sending data")

        if not self.output_q.full():
            self.output_q.put(data)
        else:
            self.logger.warning("[VP] : VISION QUEUE IS FULL")


if __name__ == "__main__" :
    from multiprocessing import Queue, Process, Event
    import sys

    is_running = Event()
    is_running.set()

    def read(input_q):
        count = 0
        while True:
            try:
            
                if not input_q.empty():
                    item = input_q.get_nowait()
                    t = str(type(item))
                    # print(t)
                    if t == "<class 'TeamControl.SSL.vision.field.GeometryData'>":
                        count += 1
                        print(item)
                        if count == 4 :
                            is_running.clear()
                            break
                    # print(type(item))
                else:
                    time.sleep(1)
                
            except KeyboardInterrupt:
                print(f" Force Quitting")
                sys.exit()
    
    logger = None
    output_q, use_grSim, vision_port = Queue(), True, 10006

    vision = Process(target=VisionProcess.run_worker,args=(is_running,logger,output_q, use_grSim, vision_port))
    reader = Process(target=read,args=(output_q,))
    
    vision.start()
    reader.start()
    vision.join()
    reader.join()