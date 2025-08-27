# Introduction 
TODO: Give a short introduction of your project. Let this section explain the objectives or the motivation behind this project. 

# Getting Started
TODO: Guide users through getting your code up and running on their own system. In this section you can talk about:
1.	Installation process
2.	Software dependencies
3.	Latest releases
4.	API references

# Build and Test
TODO: Describe and show how to build your code and run the tests. 

# Contribute
TODO: Explain how other users and developers can contribute to make your code better. 

If you want to learn more about creating good readme files then refer the following [guidelines](https://docs.microsoft.com/en-us/azure/devops/repos/git/create-a-readme?view=azure-devops). You can also seek inspiration from the below readme files:
- [ASP.NET Core](https://github.com/aspnet/Home)
- [Visual Studio Code](https://github.com/Microsoft/vscode)
- [Chakra Core](https://github.com/Microsoft/ChakraCore)

# Datasets
There are list of open-source raw datasets 

 - [dataset 1](https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip)
 - [dataset 2](https://universe.roboflow.com/rohaan-amir/pill_dataset-hrnsh/dataset/2)
 - [dataset 3](https://universe.roboflow.com/muhammad-amir-hpsbb/inspection-system/dataset/1)
 - [dataset 4](https://universe.roboflow.com/brianup/drugdetect1/dataset/6)
 - [dataset 5](https://universe.roboflow.com/brianup/drugdetect4/dataset/1)
 - [dataset 6](https://universe.roboflow.com/abstract/pillcount/dataset/3)
 - [dataset 7](https://universe.roboflow.com/nguyen-minh-ly/my_dataset-dykre/dataset/1)
 - [dataset 8](https://universe.roboflow.com/ibsp-defrx/detect-count-and-visualize-object-detection-3zv4p/dataset/4)
 - [dataset 9](https://universe.roboflow.com/ai-3arir/pill_iteration4/dataset/8)
 - [dataset 10](https://app.roboflow.com/default-dik37/pill-counter-bggxh/1)

Combined datasets that were used to train a models:
 - [combined_dataset_v1](https://drive.google.com/file/d/1EM9-8QYWJygpt08ZQGbLbqMTNtMBUyTW/view?usp=sharing) contains 1 class - pill
 - [combined_dataset_v3](https://drive.google.com/file/d/1NfzMidJUUF8pyUoPbDuaqn5Vtb5ktKBp/view?usp=sharing) contains 4 classes - round pill, long pill, capsule pill, oval pill


# Run on Jetson Nano
```
sudo docker run -d --ipc=host --runtime=nvidia --gpus all --device /dev/video0 --privileged -v /home/alex/repos/ai-pills-case:/repo -p 80:8501 -e DEBUG=true -e SKIP_FRAMES=1 --entrypoint /repo/run_app.sh ultralytics/ultralytics:latest-jetson-jetpack4
```

# Autostart on Jetson Nano
1. create file `/etc/systemd/system/ai-pills.service` with content
```
[Unit]
Description=AI Pills Docker Service
After=network-online.target docker.service
Requires=docker.service
Wants=network-online.target

[Service]
Type=exec
Restart=always
RestartSec=60
TimeoutStartSec=300
ExecStartPre=-/usr/bin/docker rm -f ai-pills-container
ExecStart=/usr/bin/docker run \
  --name ai-pills-container \
  --ipc=host --runtime=nvidia \
  --gpus all \
  --device /dev/video0 \
  --privileged \
  -v /home/alex/repos/ai-pills-case:/repo \
  -p 80:8501 \
  -e DEBUG=true \
  -e SKIP_FRAMES=1 \
  --entrypoint /repo/run.sh \
  ultralytics/ultralytics:latest-jetson-jetpack4
ExecStop=/usr/bin/docker stop ai-pills-container

[Install]
WantedBy=multi-user.target
```
2. run 
```
sudo systemctl daemon-reexec
sudo systemctl daemon-reload
sudo systemctl enable ai-pills.service
sudo systemctl start ai-pills.service
```
3. to stop autostart 
```
sudo systemctl stop ai-pills.service
sudo systemctl disable ai-pills.service
```
4. to restart service
```
sudo systemctl daemon-reload # if you make changes to ai-pills.service file
sudo systemctl restart ai-pills.service
```