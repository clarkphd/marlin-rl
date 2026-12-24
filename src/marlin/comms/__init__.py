"""Communications between platforms."""

from marlin.comms.modem import Modem, phorcys
from marlin.comms.network import NETWORKS, AcousticNetwork, Message, Network, PerfectNetwork, Record

__all__ = [
    "NETWORKS",
    "AcousticNetwork",
    "Message",
    "Modem",
    "Network",
    "PerfectNetwork",
    "Record",
    "phorcys",
]
