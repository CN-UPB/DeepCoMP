FROM python:3.12-slim

# installation
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    ffmpeg rsync
RUN pip install --no-cache-dir deepcomp

# start tensorboard and http server (for rendered videos)
ADD docker_start.sh docker_start.sh
RUN chmod +x docker_start.sh
CMD ./docker_start.sh

# expose corresponding ports
EXPOSE 6006 8000
