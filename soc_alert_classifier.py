import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report



# NSL-KDD's file has no header row, so giving it column names
column_names = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

#LOAD DATA
train_data = pd.read_csv("KDDTrain+.txt", header=None, names=column_names)
# print(train_data.iloc[0])  # to see a full single row =  (which is a network connection)
#print("shape: ", train_data.shape)  # shows rows x columns
#print(train_data.head())  # shows first 5 rows. - to see if columns lined up correctly.

# Load the official test file the same way we loaded the training file
test_data = pd.read_csv("KDDTest+.txt", header=None, names=column_names)




# BUILD BINARY LABELS
binary_labels = []
for label_value in train_data["label"]:
    if label_value == "normal":
        binary_labels.append(0)
    else:
        binary_labels.append(1)


train_data["label_binary"] = binary_labels
#print(train_data["label_binary"].value_counts())  # shows how many normal vs attack rows we have

# # build the binary label for test data
binary_labels_test = []
for label_value in test_data["label"]:
    if label_value == "normal":
        binary_labels_test.append(0)
    else:
        binary_labels_test.append(1)


test_data["label_binary"] = binary_labels_test



###### FIND every unique value on the protocol_type column
unique_protocols = train_data["protocol_type"].unique()
#print("unique protocols: ", unique_protocols)  # shows unique values in the protocol_type
#print("protocoltypes: " ,train_data["protocol_type"].iloc[0:10])  # shows how many rows for each unique value in the protocol_type
#print("protocoltypes: " ,train_data["protocol_type"].value_counts())  # shows how many rows for each unique value in the protocol_type
for protocol in unique_protocols:
    new_column_values = []

    for value in train_data["protocol_type"]:
        if value == protocol:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "protocol_" + protocol
    train_data[new_column_name] = new_column_values

#print(train_data.columns.to_list())  # shows all the column names in the train_dataframe

train_data = train_data.drop(columns=["protocol_type"]) # we dont want this text column anymore, we have the new columns for each unique value in it.

#print(train_data.columns.to_list()) # protocol_type  removed.

unique_services = train_data["service"].unique()
#print("unique services: ", unique_services)  # shows unique values in the service

for service in unique_services:
    new_column_values = []

    for value in train_data["service"]:
        if value == service:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "service_" + service
    train_data[new_column_name] = new_column_values

train_data = train_data.drop(columns=["service"]) 

#print(train_data.columns.to_list()) # service removed.
unique_flags = train_data["flag"].unique()
print("unique flags: ", unique_flags)  # shows unique values in the flag

for flag in unique_flags:
    new_column_values = []

    for value in train_data["flag"]:
        if value == flag:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "flag_" + flag
    train_data[new_column_name] = new_column_values

train_data = train_data.drop(columns=["flag"])  # we dont want this text column anymore, we have the new columns for each unique value in it.
#print(train_data.columns.to_list())  # flag removed.


########################## Now same fot test data
unique_protocols = test_data["protocol_type"].unique()
for protocol in unique_protocols:
    new_column_values = []

    for value in test_data["protocol_type"]:
        if value == protocol:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "protocol_" + protocol
    test_data[new_column_name] = new_column_values

test_data = test_data.drop(columns=["protocol_type"])

unique_services = test_data["service"].unique()
for service in unique_services:
    new_column_values = []

    for value in test_data["service"]:
        if value == service:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "service_" + service
    test_data[new_column_name] = new_column_values

test_data = test_data.drop(columns=["service"])

unique_flags = test_data["flag"].unique()
for flag in unique_flags:
    new_column_values = []

    for value in test_data["flag"]:
        if value == flag:
            new_column_values.append(1)
        else:
            new_column_values.append(0)

    new_column_name = "flag_" + flag
    test_data[new_column_name] = new_column_values

test_data = test_data.drop(columns=["flag"])  # we dont want this text column anymore, we have the new columns for each unique value in it.





# -------------- ------------
# separate the features into X and answers into Y.
#y is the anser column - we want to predict this column. 0 = normal, 1 = attack
y = train_data["label_binary"]

#X is everything else, except the columns that shouldnt be inputs:
#"label"        -> text version, replaced by label_binary
#"label_binary" -> this IS the answer, can't also be an input
#"difficulty"    -> metatrain_data about the train_dataset, not a real network feature 

x = train_data.drop(columns=["label", "label_binary", "difficulty"])

print("X shape: ", x.shape)  # shows rows x columns
print("Y shape: ", y.shape)  # shows rows x columns


# Hold back 20% of the train_data to test on later - the model never sees this during training
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print(x_train.shape)
print(x_test.shape)

#create a model, an empty forest. not trained yet.
model =RandomForestClassifier(n_estimators=100, random_state=42)

# Train it - this is where the model looks at X_train and y_train together
# and figures out which yes/no questions best separate normal from attack
model.fit(x_train, y_train)

print("Training done")

# Ask the trained model to predict on the test set (it hasn't seen these rows)
y_predictions = model.predict(x_test)

print(y_predictions[:20])   # first 20 predictions, just to look at
print(y_test[:20].values)   # first 20 real answers, to eyeball compare



# Compare ALL 25,195 predictions against the real answers at once
matrix = confusion_matrix(y_test, y_predictions)
print(matrix)

report = classification_report(y_test, y_predictions, target_names=["normal", "attack"])
print(report)