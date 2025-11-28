Arjun Sudhalkar, Aditya Ahlawat, Aksh Patel
CS 439 Project Proposal - Forecasting Solar Radiation Based on Historical
Trends
Purpose:
Our aim with the project is to use real-time data from certain locations to pinpoint the
likelihood of solar radiation impacting a certain point. With available data, it is now possible to
leverage machine learning algorithms to predict the amount of solar radiation that will hit a
certain point. The purpose of this project is to help solar energy companies pinpoint locations of
high solar radiation so they can optimize the positioning of solar panels for better results. The
idea behind this is to deal with the rapid rise in climate change that is costing the Earth many of
its natural resources. Many solar companies are not successfully deploying solar energy as it is
still a challenge to identify where to place solar technology to optimize retrieval of solar energy.
With accurate predictio, it is more possible to see long term locations that have high levels of
radiation to identify high-radiation hotspots to harness solar energy.
Approach:
For our approach, we will pull data via API from sources like NASA POWER and NREL
NSRDB which have timestamped data on various features across various geolocations. The
features included are not dependent on location, so this data can be used for any location. This
data will contain features like wind, energy, and solar conditions that can be used to predict
levels of solar radiation. The first step after getting this data will be to clean the data and process
it into a clean table. To do this, we will set up an Apache Kafka messaging queue to stall
high-throughput requests. Then, in a python function we can clean the data and update it a
PostgreSQL database. This data can easily be converted to a clean CSV after we are done
processing all of the data. After this data processing is done, we will go into the machine
learning aspect of the project to train and evaluate the regression while also considering using an
LSTM model to capture the time-series nature of the data.
This directly ties into the practices we went over in class where we talked about cleaning
and processing data, and then using this to predict outcomes with machine learning. The
techniques that will be mentioned are pulled directly from content in lecture, included various
types of regression that we will use.
Novelty & Importance:
To speak about importance, this is important because of the climate demands that are
coming in the future. With the rise of AI, electric cars, and new technologies, the growing energy
demands of the world are far surpassing how much we can safely generate at the moment. To
cope with this, there is a growing push for adopting renewable energy as a source to cope up with
the environmental and financial costs that come with non-renewable forms. Our project focuses
on the solar panel form of energy which is a leading grower in terms of renewable energy. Solar
panels are the most plentiful form of renewable energy that is available as of now. Rather than
the overhead costs of using wind or dams, solar panels have lower overhead costs, making them
the easiest to implement forms of renewable energy. With this in mind, our project focuses on
optimizing this form of energy, so that this very easy to implement form can be targeted to be
positioned in high radiation areas. This will help solar energy companies capture areas that will
provide most valuable supplies of energy and will also reduce the odds of having a solar panel
system implemented in a low-radiation zone.
Plan:
-
-
-
-
Data Retrieval and Processing:
-
The first step of our proposal will be to use NASA APIs to pull data that will
come in a JSON format. This data can be collected every hour via an API call that
be pushed to a messaging queue (Apache Kafka). The next step will be to persist
this data to a PostgreSQL database that can hold this data for a long period of time
in a consistent format.
-
After this data has been gathered we can keep updating the DB but also convert to
a CSV for easy manipulation and processing with Pandas.
Prediction:
-
First, we will do some exploration and some unsupervised learning to understand
the trends in this data. This can help us understand if two features are very
correlated and to see if the data can highlight some trends.
-
This can help us see if there are more trends in the data already to note to the
users before the model is applied.
-
We will then split the data into testing and training sets and then use this to train a
regression model.
-
We will use machine learning algorithms like Linear Regression to predict the
amount of solar radiation based on the features given. This will directly show us
how each factor is impacting the output so companies can easily get the causes for
high radiation and change their practices optimally.
-
Regression is valuable to predict continuous variables, so we can predict the
amount of radiation. We will define some threshold, (the average of succesful
radiation spots) so that we can tell the user whether or not to deploy solar panels
on that location based on the model output. This can be a high value output to the
user and help them properly know locations to place solar panels in.
Steps to Implement:
-
This will be in the form of a pipeline where users can enter in coordinates for a
certain location, and based on live features pulled from NASA, forecasts will be
brought up for the next year. This can help someone decide whether or not it is
profitable to put up a solar panel in that location.
Getting Success
-
From the metrics we learned in class, we will use the testing accuracy of our
model against the testing data so that we can see how good the prediction is.
-
-
Moreover, we will see how this pans out in terms of already successful solar
hotspots and we can see if the model correctly predicts high success solar
radiation spots.
Prior Works:
-
We have seen data on this, but no project that uses machine learning to identify
radiation hotspots in our research online. We have found some research that
shows that using these features can lend accurate in predictions.