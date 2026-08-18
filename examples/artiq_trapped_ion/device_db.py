"""Empty ARTIQ device database for the no-hardware contract simulator."""

# The reference experiment requests only ARTIQ's virtual scheduler device, so
# proving the scheduler/dataset contract requires no core or laboratory device.
device_db = {}
