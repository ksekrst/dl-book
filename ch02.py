print("Hello, world!")
def subtract_one(my_variable): #this is the first line of code
    return (my_variable - 1)#this is the second line...
print(subtract_one(53))
def if_block(condition):
    if condition==1:
        return 1
    elif condition==0:
        print("Invalid input")
    else:
        print("Error")
someListOfInts = [0,1,2,3,4,5]
for item in someListOfInts:
    newvalue = 10*item
    print(newvalue)
print(newvalue)
room_temperature = 14
while room_temperature != 20:
    room_temperature = room_temperature + 2
    print(room_temperature)
employees={"Tom":{"height":176.6}, "Ron":{"height":180, "skills": ["DIY", "Saxophone playing"], "room":12}, "April":"Employee did not fill the form"}
with open("myFile.json", "w") as json_file:
    json_file.write(str(employees))
with open("myFile.json", 'r', encoding='utf-8') as text:
    for line in text:
        wholeJSON = eval(line)
